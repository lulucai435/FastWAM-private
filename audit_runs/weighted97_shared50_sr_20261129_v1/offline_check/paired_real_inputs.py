"""Paired first-eight-action errors on six frozen, out-of-calibration RGB inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parents[1]
BASE = AUDITS / "action_residual_acs_20261019_v1"
COHORT = AUDITS / "task_terminal97_all50_20261125_v1"
sys.path[:0] = [str(BASE), str(BASE / "source/src")]
from runtime import ActionLoop, adapt_infer


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def plan():
    cohort = read(COHORT / "COHORT.json")
    calibration = {e["episode_index"] for e in cohort["episodes"] if e["split"] == "calibration"}
    samples = []
    for task in sorted(cohort["tasks"])[:2]:
        episode = next(e for e in cohort["episodes"] if e["task"] == task and e["split"] == "validation")
        inputs = read(COHORT / "inputs/validation" / task / "INPUTS.json")
        selected = sorted((r for r in inputs if r["episode_index"] == episode["episode_index"]),
                          key=lambda r: r["frame_index"])
        assert len(selected) == 3 and [r["frame_index"] for r in selected] == episode["frames"]
        assert episode["episode_index"] not in calibration
        samples.extend(selected)
    return samples


def load_model():
    assets = read(BASE / "BASE_EXECUTION_MANIFEST.json")["assets"]["robotwin"]
    with initialize_config_dir(config_dir=str(BASE / "source/configs"), version_base="1.3"):
        cfg = compose(config_name="sim_robotwin", overrides=["task=robotwin_uncond_3cam_384_release_1e-4"])
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cpu")
    # mmap changes on-disk IO only. Enforce complete and exact state dicts.
    ckpt = torch.load(assets["checkpoint"], mmap=True, map_location="cpu", weights_only=True)
    model.mot.load_state_dict(ckpt["mot"], strict=True)
    model.proprio_encoder.load_state_dict(ckpt["proprio_encoder"], strict=True)
    model.eval()
    return model


def compare_one(model, loops, row, prompt_cache, capture_dir, output_dir):
    path = Path(row["file"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["observation_sha256"]
    with np.load(path) as raw:
        item = {k: torch.from_numpy(raw[k].copy()) for k in ("input_image","proprio","initial_noise")}
        prompt = str(raw["prompt"].item())
    if prompt not in prompt_cache:
        prompt_cache[prompt] = model.encode_prompt(prompt)
    context, context_mask = prompt_cache[prompt]
    key = f'{row["task"]}_ep{row["episode_index"]}_f{row["frame_index"]}'
    actions = {}
    noise_sha = hashlib.sha256(item["initial_noise"].numpy().tobytes()).hexdigest()
    def compare(*args):
        initial_noise = item["initial_noise"].reshape(1,32,14).bfloat16()
        if capture_dir:
            capture_dir.mkdir(parents=True, exist_ok=True)
            destination = capture_dir / f"{key}.pt"
            tmp = destination.with_suffix(".partial")
            torch.save({"args": args, "observation": row}, tmp)
            tmp.replace(destination)
        for arm, loop in loops.items():
            assert torch.equal(args[0], initial_noise)
            actions[arm] = loop(*args).detach().float().numpy()[0].copy()
        return torch.from_numpy(actions["full300"]).to(torch.bfloat16).unsqueeze(0)
    infer = adapt_infer(model, compare)
    action = infer(prompt=None, context=context, context_mask=context_mask, **item,
                   action_horizon=32, num_inference_steps=10, sigma_shift=5., rand_device="cpu",
                   tiled=False, compile_action_infer=False)["action"]
    assert np.array_equal(action.numpy(), actions["full300"])
    assert all(a.shape == (32,14) and np.isfinite(a).all() for a in actions.values())
    np.savez(output_dir / f"{key}.npz", **actions)
    result = dict(**row, array_file=f"{key}.npz", noise_sha256=noise_sha)
    for k in ("plain97","weighted97"):
        diff = actions[k].astype(np.float64) - actions["full300"]
        result[k] = {"prefix8_rmse": float(np.sqrt(np.mean(diff[:8]**2))),
                     "all32_rmse": float(np.sqrt(np.mean(diff**2)))}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout48", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(8)
    samples = plan()
    output_dir = HERE
    if opts.heldout48:
        output_dir = HERE / "heldout48"
        output_dir.mkdir(exist_ok=True)
        samples = read(AUDITS / "bac_transfer_verification_20261129_v1/causal/PROTOCOL.json")["states"]
        calibration = {e["episode_index"] for e in read(COHORT/"COHORT.json")["episodes"] if e["split"] == "calibration"}
        assert len(samples) == 48 and len({r["observation_sha256"] for r in samples}) == 48
        assert len({r["task"] for r in samples}) == len({r["episode_index"] for r in samples}) == 16
        assert not any(r["episode_index"] in calibration or r["split"] != "validation" for r in samples)
    write(output_dir / "COHORT.json", samples)
    bank_plain = read(AUDITS / "acs50_joint_20261129_v1/bank/SCHEDULES.json")["by_budget"]["97"]
    bank_weighted = read(HERE.parent / "bank/SCHEDULES.json")["by_budget"]["97"]
    print("Loading native FastWAM components and released MoT", flush=True)
    model = load_model()
    print("Loaded model", flush=True)
    loops = {"full300": ActionLoop(model), "plain97": ActionLoop(model, bank_plain["mask"]),
             "weighted97": ActionLoop(model, bank_weighted["mask"])}
    prompt_cache = {}
    capture_dir = os.environ.get("FASTWAM_REAL_REPLAY_DIR")
    rows = []
    for sample in samples:
        print("Input", sample["task"], sample["episode_index"], sample["frame_index"], flush=True)
        rows.append(compare_one(model, loops, sample, prompt_cache, Path(capture_dir) if capture_dir else None, output_dir))
        result = {"scope":"CPU BF16 eager, real VAE/T5/video prefill and released action expert, normalized action units",
                  "torch": str(torch.__version__), "scheduled": len(samples), "completed": len(rows),
                  "mask_sha256": {"plain97":bank_plain["mask_sha256"],"weighted97":bank_weighted["mask_sha256"]},
                  "mean_prefix8_rmse": {k: float(np.mean([r[k]["prefix8_rmse"] for r in rows]))
                                        for k in ["plain97", "weighted97"]}, "states": rows}
        write(output_dir / "RESULTS.json", result)
        print("Completed", len(rows), result["mean_prefix8_rmse"], flush=True)


if __name__ == "__main__":
    main()
