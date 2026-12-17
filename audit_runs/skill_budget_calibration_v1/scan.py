"""Replay four shared masks on identical action-loop inputs from frozen demonstration states."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from schedule_bank import schedules
from demo_cohort import ROOT, SOURCE, read, sha, write

BASE = ROOT.parent / "action_residual_acs_20261019_v1"
RUNTIME = ROOT.parent / "fixed60_all50_20261203_v1/routes"
sys.path.insert(0, str(BASE))
from model_io import inputs, load_model
from legacy_runtime import adapt_infer
sys.path.insert(0, str(RUNTIME))
from runtime_no_coverage import ActionLoop

BUDGETS = (60, 68, 97, 150, 300)


class Capture:
    def __init__(self, model):
        self.loop = ActionLoop(model)
        self.args = None

    def __call__(self, *args):
        self.args = args
        return self.loop(*args)


def prediction(value):
    result = value.float().detach().cpu().numpy().reshape(32, 14)
    assert np.isfinite(result).all()
    return result[:8].copy()


def lookup(split):
    path = (SOURCE if split == "calibration" else ROOT) / "inputs" / split / "INPUTS.json"
    rows = read(path)
    keys = {(r["episode_index"], r["frame_index"]): r for r in rows}
    assert len(keys) == len(rows) == (1200 if split == "calibration" else 900)
    return keys


@torch.inference_mode()
def main():
    cohort = read(ROOT / "DEMO_COHORT.json")
    assert cohort["labeler_sha256"] == sha(ROOT / "skill_labels.py")
    schedules_by_budget = schedules()
    assert set(schedules_by_budget) == set(BUDGETS)
    context = dict(cohort=sha(ROOT / "DEMO_COHORT.json"), implementation=sha(Path(__file__)),
                   runtime=sha(RUNTIME / "runtime_no_coverage.py"), reference_runtime=sha(BASE / "legacy_runtime.py"),
                   checkpoint=read(BASE / "BASE_EXECUTION_MANIFEST.json")["assets"]["robotwin"]["checkpoint_sha"],
                   masks={str(b): schedules_by_budget[b]["mask_sha256"] for b in BUDGETS})
    digest = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    engine = ROOT / "runtime"
    engine.mkdir(exist_ok=True)
    write(engine / "scan_identity.json", context)
    model, metadata = load_model(engine)
    write(engine / "model.json", metadata)
    cap = Capture(model)
    infer = adapt_infer(model, cap)
    loops = {b: ActionLoop(model, mask=schedules_by_budget[b]["mask"]) for b in BUDGETS if b != 300}
    noise = torch.randn((1, 32, 14), generator=torch.Generator().manual_seed(42))
    stats = read(Path(metadata["assets"]["stats"]))["state"]["default"]
    grippers = [6, 13]
    for split in ("calibration", "validation"):
        directory = ROOT / "predictions" / split
        directory.mkdir(exist_ok=True, parents=True)
        rows = [r for r in cohort["states"] if r["split"] == split]
        observations = lookup(split)
        assert set(observations) == {(r["episode_index"], r["frame_index"]) for r in rows}
        for i, row in enumerate(rows, 1):
            ep, frame = row["episode_index"], row["frame_index"]
            obs = observations[ep, frame]
            assert obs["task"] == row["task"] and obs["split"] == split
            path = directory / f"ep{ep:06d}_f{frame:04d}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as record:
                    assert str(record["identity"]) == digest and str(record["observation_sha256"]) == obs["observation_sha256"]
                    assert record["actions"].shape == (5, 8, 14) and np.isfinite(record["actions"]).all()
                continue
            kwargs = inputs(obs)
            assert torch.equal(kwargs["initial_noise"], noise)
            # Decode the saved fp32 proprio rather than the staged bf16 tensor when checking boundary values.
            with np.load(obs["file"], allow_pickle=False) as data:
                actual = data["proprio"][0, grippers] * (np.asarray(stats["global_std"])[grippers] + 1e-8) + np.asarray(stats["global_mean"])[grippers]
            np.testing.assert_allclose(actual, row["openings"], atol=2e-6, rtol=0)
            full = prediction(infer(**kwargs)["action"])
            with torch.inference_mode():
                actions = [prediction(loops[b](*cap.args)) for b in BUDGETS[:-1]] + [full]
            if i == 1:
                np.testing.assert_array_equal(prediction(cap.loop(*cap.args)), full)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, budgets=BUDGETS, actions=np.stack(actions), identity=digest,
                                    observation_sha256=obs["observation_sha256"])
            tmp.replace(path)
            if i == 1 or i % 50 == 0:
                print(f"{split} {i}/{len(rows)}  {row['task']}", flush=True)
        from select_budget import finish_split
        finish_split(split)


if __name__ == "__main__":
    main()
