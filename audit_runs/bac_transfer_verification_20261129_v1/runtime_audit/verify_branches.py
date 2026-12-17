"""Compare the deployed BAC loop with independent cache hooks on the native denoiser."""
import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parents[1]
BASE = AUDITS / "action_residual_acs_20261019_v1"
BAC = AUDITS / "full_bac_20261021_v1"
sys.path[:0] = [str(BASE / "source/src"), str(BAC)]
from bac_runtime import BACLoop
from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from fastwam.models.wan22.wan_video_dit import precompute_freqs_cis


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def released_action_model():
    assets = json.loads((BASE / "BASE_EXECUTION_MANIFEST.json").read_text())["assets"]["robotwin"]
    ckpt = torch.load(assets["checkpoint"], mmap=True, weights_only=True, map_location="cpu")
    action_prefix = "mixtures.action."
    params = {k[len(action_prefix):]: v for k, v in ckpt["mot"].items() if k.startswith(action_prefix)}
    assert all(v.dtype == torch.bfloat16 for v in params.values())
    checksum = file_sha(Path(assets["checkpoint"]))
    assert checksum == assets["checkpoint_sha"]
    with torch.device("meta"):
        action = ActionDiT(hidden_dim=1024, action_dim=14, ffn_dim=4096, text_dim=4096,
                           freq_dim=256, eps=1e-6, num_heads=24, attn_head_dim=128, num_layers=30)
    action.load_state_dict(params, assign=True, strict=True)
    action.freqs = precompute_freqs_cis(action.attn_head_dim)
    # The isolated action path reads already-computed video K/V; no video modules run.
    mot = MoT({"action": action, "video": action}).eval()
    model = SimpleNamespace(device="cpu", action_expert=action.eval(), mot=mot,
                            infer_action_scheduler=WanContinuousFlowMatchScheduler())
    return model, dict(checkpoint=assets["checkpoint"], checkpoint_sha256=checksum,
                       action_keys=len(params), action_parameters=sum(p.numel() for p in action.parameters()))


def get_state(model):
    state = json.loads((BASE / "INPUTS.json").read_text())["states"][3]
    assert file_sha(Path(state["file"])) == state["observation_sha256"]
    with np.load(state["file"]) as z:
        noise = torch.from_numpy(z["initial_noise"].copy()).reshape(1, 32, 14).bfloat16()
    g = torch.Generator().manual_seed(20261129)
    def draw(*shape):
        return torch.randn(shape, generator=g).bfloat16()
    text = draw(1, 7, 4096)
    text_mask = torch.tensor([[True, True, False, True, True, False, True]])
    video_keys = [draw(1, 11, 3072) for _ in range(30)]
    video_values = [draw(1, 11, 3072) for _ in range(30)]
    mask = torch.ones(32, 43, dtype=torch.bool)
    mask[::2, 1] = False
    mask[1::2, 3] = False
    timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(10, "cpu", torch.bfloat16, 5)
    return (noise, text, text_mask, video_keys, video_values, mask, timesteps, deltas), state


class NativeBranchHooks:
    """Always run the native forward. Replace only its finished additive contribution."""
    def __init__(self, mask):
        self.mask = mask
        self.history = {}
        self.step = -1

    def remember_or_reuse(self, branch, fresh):
        if self.mask[self.step, branch]:
            previous = max(i for i in range(self.step) if not self.mask[i, branch])
            value = self.history[previous, branch]
        else:
            value = fresh
        self.history[self.step, branch] = value
        return value

    def attention_or_ffn(self, layer, _module, args, native_output):
        x, gate, raw_branch = args
        branch = 3 * layer
        # Frozen native MoT calls the same gate module twice per layer: attention then FFN.
        if (self.step, branch) in self.history:
            branch += 2
        assert (self.step, branch) not in self.history
        value = self.remember_or_reuse(branch, gate * raw_branch)
        return x + value if self.mask[self.step, branch] else native_output

    def cross_attention(self, layer, _module, _args, native_output):
        return self.remember_or_reuse(3 * layer + 1, native_output)

    def apply(self, model, args):
        noise, text, text_mask, keys, values, attention_mask, ts, ds = args
        x = noise
        predictions = []
        with ExitStack() as hooks:
            for layer, block in enumerate(model.action_expert.blocks):
                for module, function in [(block.gate, self.attention_or_ffn),
                                         (block.cross_attn, self.cross_attention)]:
                    hook = module.register_forward_hook(partial(function, layer))
                    hooks.callback(hook.remove)
            for self.step, (t, delta) in enumerate(zip(ts, ds)):
                velocity = FastWAM._denoise_action_with_video_cache(
                    model, x, t.reshape(1), text, text_mask, keys, values, attention_mask)
                predictions.append(velocity)
                x = model.infer_action_scheduler.step(velocity, delta, x)
        assert len(self.history) == 900
        return x, predictions


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="adjust_bottle")
    parser.add_argument("--threads", type=int, default=6)
    opts = parser.parse_args()
    torch.set_num_threads(opts.threads)
    model, info = released_action_model()
    args, state = get_state(model)
    bank = AUDITS / "full_bac50_sr_20261125_v1/SCHEDULES.json"
    entry = json.loads(bank.read_text())["by_task"][opts.task]
    mask = np.asarray(entry["mask"])
    assert mask.dtype == bool and mask.shape == (10, 90) and not mask[0].any()
    oracle = NativeBranchHooks(mask)
    expected, predictions = oracle.apply(model, args)
    assert torch.isfinite(expected).all()
    observed = set()
    def compare(step, branch, value, reused):
        assert reused == mask[step, branch] and (step, branch) not in observed
        torch.testing.assert_close(value, oracle.history[step, branch], rtol=0, atol=0)
        observed.add((step, branch))
    head_values = []
    hook = model.action_expert.head.register_forward_hook(lambda _m, _a, out: head_values.append(out))
    try:
        actual = BACLoop(model, mask=mask, observer=compare)(*args)
    finally:
        hook.remove()
    assert len(observed) == 900 and len(head_values) == 10
    for pred, obs in zip(predictions, head_values):
        torch.testing.assert_close(pred, obs, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    output = dict(**info, task=opts.task, mask_sha256=entry["mask_sha256"],
                  mask_source=str(bank.relative_to(AUDITS)), source_file_sha256={
                      str(p.relative_to(AUDITS)): file_sha(p) for p in [
                          BAC / "bac_runtime.py", BASE / "source/src/fastwam/models/wan22/mot.py",
                          BASE / "source/src/fastwam/models/wan22/fastwam.py",
                          BASE / "source/src/fastwam/models/wan22/action_dit.py"]},
                  torch=str(torch.__version__), backend="CPU BF16 eager", threads=opts.threads,
                  conditioning="synthetic nonconstant video K/V and masked text; saved action noise",
                  state_id=state["state_id"], state_sha256=state["observation_sha256"],
                  branch_choices_one_denoising_step_one_layer=sorted({tuple(map(int, row)) for row in mask.reshape(-1,3)}),
                  dtype=str(actual.dtype), action_shape=list(actual.shape), exact_branch_tensors=len(observed),
                  fresh=int((~mask).sum()), reused=int(mask.sum()), exact_velocities=len(predictions),
                  exact_actions=torch.equal(actual, expected), max_abs_action_error=(actual-expected).abs().max().item(),
                  final_action_sha256=hashlib.sha256(actual.view(torch.uint16).numpy().tobytes()).hexdigest())
    path = HERE / f"{opts.task}.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path, json.dumps({k: output[k] for k in ["fresh","reused","exact_branch_tensors","exact_velocities","exact_actions"]}), flush=True)


if __name__ == "__main__":
    main()
