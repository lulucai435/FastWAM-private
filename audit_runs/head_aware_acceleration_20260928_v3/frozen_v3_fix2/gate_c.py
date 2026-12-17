"""Gate C: frozen per-head masks and matched controls on all 108 states."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from gate_a import ASSETS, HERE, SOURCE, V1, denoise_kwargs, digest, load_state, write
from gate_b import rng_state, same_rng
from intervention import intervene


def all_states():
    states = json.loads((HERE / "INPUTS.json").read_text())["states"]
    assert len(states) == 108
    assert len({tuple(s["key"][:3]) for s in states}) == 36
    assert sum(s["key"][2] == 0 for s in states) == 36
    return states


def configurations(assignment_dir: Path):
    manifest = json.loads((assignment_dir / "manifest.json").read_text())
    assert manifest["candidate_thresholds"] == [.001, .01, .05]
    for filename, expected in manifest["files"].items():
        assert digest(assignment_dir / filename) == expected
    configs = {}
    for row in manifest["assignments"]:
        name = row["name"]
        configs[name + "_head_aware"] = np.load(assignment_dir / f"{name}_head_aware.npy", allow_pickle=False)
        for seed in (3407, 3408, 3409):
            configs[name + f"_random_{seed}"] = np.load(assignment_dir / f"{name}_random_{seed}.npy", allow_pickle=False)
        configs[name + "_uniform_budget"] = np.load(assignment_dir / f"{name}_uniform_budget.npy", allow_pickle=False)
    assert len(configs) == 15
    return configs


@torch.no_grad()
def main(out: Path, assignment_dir: Path):
    assert not out.exists(), out
    states = all_states()
    configs = configurations(assignment_dir)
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
    assert int(cfg.EVALUATION.replan_steps) == 10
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
                                      assignment_sha256=digest(assignment_dir / "manifest.json"),
                                      configurations=list(configs),
                                      states=[s["id"] for s in states],
                                      compiled=False, dtype=str(model.torch_dtype),
                                      numerical_path="all-head dense-mask SDPA; no compute reduction"))
    rows = []
    for state in states:
        obs, noise = load_state(evaluator, processor, state)
        kwargs = denoise_kwargs(evaluator, model, processor, cfg, state, obs, noise)
        kwargs["compile_action_infer"] = False
        with np.load(V1 / f"{state['id']:04d}.npz", allow_pickle=False) as archive:
            eager = archive["eager"].copy()
            compiled = archive["compiled"].copy()
        actions = dict(full_eager=eager, full_production=compiled)
        timings = {}
        before = rng_state()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with intervene(model, mode="assignment_full_group", assignment=next(iter(configs.values()))) as calls:
            control = model.infer_action(**kwargs)
        torch.cuda.synchronize()
        timings["full_group"] = time.perf_counter() - start
        assert same_rng(before, rng_state()) and len(calls) == 300
        actions["full_group"] = control["action"].detach().cpu().float().numpy().copy()
        for name, assignment in configs.items():
            before = rng_state()
            torch.cuda.synchronize()
            start = time.perf_counter()
            with intervene(model, mode="assignment", assignment=assignment) as calls:
                result = model.infer_action(**kwargs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            assert same_rng(before, rng_state()), (state["id"], name)
            assert len(calls) == 300 and result["sampling"]["actual_nfe"] == 10
            actions[name] = result["action"].detach().cpu().float().numpy().copy()
            timings[name] = elapsed
        path = out / f"state{state['id']:04d}.npz"
        executed = {"exec__" + name: evaluator._normalized_action_to_execution(
            torch.from_numpy(action.copy()).unsqueeze(0), processor,
            binarize_gripper=bool(cfg.EVALUATION.binarize_gripper))
            for name, action in actions.items()}
        np.savez_compressed(path, **actions, **executed)
        rows.append(dict(state_id=state["id"], key=state["key"], phase=state["phase"],
                         actions_file=path.name, seconds=timings,
                         sha256={name: hashlib.sha256(a.tobytes()).hexdigest() for name, a in actions.items()}))
        write(out / "calls.json", rows)
        print("GATE_C_STATE", state["id"], flush=True)
    write(out / "GATE_C_COMPLETE.json", dict(states=len(rows), configurations=len(configs),
                                             calls_sha256=digest(out / "calls.json")))
    print("GATE_C_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.assignments)
