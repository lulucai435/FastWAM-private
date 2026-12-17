"""Gate B: three independent, single-head eager correctness interventions."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from gate_a import ASSETS, HERE, SOURCE, V1, denoise_kwargs, digest, load_state, selected_states, write
from intervention import intervene

PILOTS = ((28, 8, "ACTION_ONLY"), (17, 14, "VIDEO_ONLY"),
          (29, 23, "VIDEO_PLUS_LOCAL_ACTION"))


def rng_state():
    return torch.get_rng_state().clone(), [x.clone() for x in torch.cuda.get_rng_state_all()]


def same_rng(a, b):
    return torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))


def one(model, kwargs, mode=None, pilot=None):
    before = rng_state()
    torch.cuda.synchronize()
    started = time.perf_counter()
    if mode is None:
        result = model.infer_action(**kwargs)
        calls = []
    else:
        with intervene(model, mode=mode, pilot=pilot) as calls:
            result = model.infer_action(**kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    assert same_rng(before, rng_state())
    assert result["sampling"]["actual_nfe"] == 10
    if mode is not None:
        assert len(calls) == 300 and calls == [(s, l) for s in range(10) for l in range(30)]
    return result["action"].detach().cpu().float().numpy().copy(), elapsed


@torch.no_grad()
def main(out: Path):
    assert not out.exists(), out
    catalog, states = selected_states()
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator

    def forbidden(*args, **kwargs):
        raise RuntimeError("Environment execution forbidden")
    evaluator.get_libero_env = evaluator.run_single_episode = forbidden
    checkpoint = ASSETS / "libero_uncond_2cam224.pt"
    stats = ASSETS / "libero_uncond_2cam224_dataset_stats.json"
    assert digest(checkpoint) == CHECKPOINT_SHA256 and digest(stats) == STATS_SHA256
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    with initialize_config_dir(config_dir=str(SOURCE / "configs"), version_base=None):
        cfg = compose(config_name="sim_libero", overrides=[
            "task=libero_uncond_2cam224_1e-4", f"ckpt={checkpoint}",
            f"EVALUATION.dataset_stats_path={stats}", f"EVALUATION.output_dir={out}",
            "EVALUATION.num_inference_steps=10", "EVALUATION.sigma_shift=5.0",
            "EVALUATION.visualize_future_video=false", "AUDIT.enabled=false",
            "FUTURE_PRIOR.enabled=false"])
    torch.set_num_threads(8)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    evaluator._load_model_checkpoint(model, str(checkpoint))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(stats)))
    assert (model.mot.num_layers, model.mot.num_heads, model.mot.attn_head_dim) == (30, 24, 128)
    out.mkdir(parents=True)
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    write(out / "manifest.json", dict(source_sha256=digest(SOURCE / "SOURCE_MANIFEST.json"),
                                      checkpoint_sha256=CHECKPOINT_SHA256,
                                      input_sha256=digest(HERE / "INPUTS.json"),
                                      gate_a_sha256=digest(HERE.parent / "results_v3" / "GATE_A_COMPLETE.json"),
                                      states=[s["id"] for s in states], pilots=PILOTS,
                                      compile=False, dtype=str(model.torch_dtype),
                                      control="single-head full-group SDPA, plus identity and eager"))
    rows = []
    for state in states:
        obs, noise = load_state(evaluator, processor, state)
        kwargs = denoise_kwargs(evaluator, model, processor, cfg, state, obs, noise)
        kwargs["compile_action_infer"] = False
        baseline, base_s = one(model, kwargs)
        with np.load(V1 / f"{state['id']:04d}.npz", allow_pickle=False) as archive:
            assert np.array_equal(baseline, archive["eager"]), state["id"]
            compiled = archive["compiled"].copy()
        identity, identity_s = one(model, kwargs, "identity")
        assert np.array_equal(identity, baseline), state["id"]
        actions = dict(eager=baseline, compiled=compiled, identity=identity)
        durations = dict(eager=base_s, identity=identity_s)
        for layer, head, rule in PILOTS:
            label = f"L{layer}_H{head}_{rule}"
            pilot = (layer, head, rule)
            full, full_s = one(model, kwargs, "pilot_full_group", pilot)
            approx, approx_s = one(model, kwargs, "pilot", pilot)
            actions[label + "_full_group"] = full
            actions[label] = approx
            durations[label + "_full_group"] = full_s
            durations[label] = approx_s
        path = out / f"state{state['id']:04d}.npz"
        np.savez_compressed(path, **actions)
        rows.append(dict(state_id=state["id"], key=state["key"],
                         action_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in actions.items()},
                         seconds=durations,
                         rmse_to_eager={k: float(np.sqrt(np.mean((v - baseline)**2))) for k, v in actions.items()},
                         max_abs_to_eager={k: float(np.max(np.abs(v - baseline))) for k, v in actions.items()}))
        write(out / "calls.json", rows)
        print("GATE_B_STATE", state["id"], flush=True)
    write(out / "GATE_B_COMPLETE.json", dict(states=len(rows), pilots=len(PILOTS),
                                             calls_sha256=digest(out / "calls.json")))
    print("GATE_B_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
