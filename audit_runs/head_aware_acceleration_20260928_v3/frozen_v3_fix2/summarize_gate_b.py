"""Summarize Gate B numerical controls and fixed-head pilot action errors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gate_a import ASSETS, HERE
from gate_b import PILOTS


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(n=int(a.size), median=float(np.median(a)), p90=float(np.percentile(a, 90)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max()))


def main(pilot_dir: Path):
    assert (pilot_dir / "GATE_B_COMPLETE.json").exists()
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import eval_libero_single as evaluator
    cfg = OmegaConf.load(pilot_dir / "config.yaml")
    assert int(cfg.EVALUATION.replan_steps) == 10
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(
        str(ASSETS / "libero_uncond_2cam224_dataset_stats.json")))
    records = []
    states = json.loads((HERE / "INPUTS.json").read_text())["states"]
    state_by_id = {s["id"]: s for s in states}
    for call in json.loads((pilot_dir / "calls.json").read_text()):
        sid = call["state_id"]
        state = state_by_id[sid]
        with np.load(pilot_dir / f"state{sid:04d}.npz", allow_pickle=False) as actions:
            eager = actions["eager"]
            eager_exec = evaluator._normalized_action_to_execution(
                torch.from_numpy(eager.copy()).unsqueeze(0), processor, binarize_gripper=True)
            for name in actions.files:
                action = actions[name]
                delta = action - eager
                exec_action = evaluator._normalized_action_to_execution(
                    torch.from_numpy(action.copy()).unsqueeze(0), processor, binarize_gripper=True)
                where = np.unravel_index(int(np.argmax(np.abs(delta))), delta.shape)
                records.append(dict(state_id=sid, suite=state["key"][0], task=int(state["key"][1]),
                                    method=name, rmse_h32=float(np.sqrt(np.mean(delta**2))),
                                    rmse_first4=float(np.sqrt(np.mean(delta[:4]**2))),
                                    rmse_first_e=float(np.sqrt(np.mean(delta[:10]**2))),
                                    max_abs=float(np.abs(delta[where])),
                                    max_position=int(where[0]), max_channel=int(where[1]),
                                    gripper_changed_h32=int((exec_action[:, -1] != eager_exec[:, -1]).sum()),
                                    gripper_changed_first_e=int((exec_action[:10, -1] != eager_exec[:10, -1]).sum())))
    by_method = {}
    for name in sorted({r["method"] for r in records}):
        rows = [r for r in records if r["method"] == name]
        by_method[name] = dict(rmse_h32=stats([r["rmse_h32"] for r in rows]),
                               rmse_first4=stats([r["rmse_first4"] for r in rows]),
                               rmse_first_e=stats([r["rmse_first_e"] for r in rows]),
                               max_abs=max(rows, key=lambda r:r["max_abs"]),
                               gripper_changed_first_e_states=sum(r["gripper_changed_first_e"] > 0 for r in rows))
    for layer, head, rule in PILOTS:
        name = f"L{layer}_H{head}_{rule}"
        assert name in by_method and name + "_full_group" in by_method
    (pilot_dir / "numerical_controls.json").write_text(json.dumps(dict(per_state=records,
        summary=by_method, baseline="original eager", replan_steps=10,
        note="Pilot uses full QKV and dense masking; no acceleration claim"), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, required=True)
    main(parser.parse_args().pilot_dir)
