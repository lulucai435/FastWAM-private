"""Read-only numerical verification of the bounded released-checkpoint audit.

Checks saved data independently of the analysis implementation. This does not
claim that cached sigma=1 / Nmax identity controls are independent model repeats.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "LIBERO"))
os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / "configs" / "libero_runtime"))
from libero.libero import benchmark, get_libero_path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, context):
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-8, err_msg=context)


def rmse(delta):
    return float(np.sqrt(np.mean(np.square(np.asarray(delta, dtype=np.float64)))))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify(root: Path, analysis: Path) -> dict:
    paths = sorted((root / "adaptive_refinement_audit" / "episodes").glob("*.json"))
    check(len(paths) == 12, "Expected four tasks x three episodes")
    stats_path = Path("/data/ckpt/FastWAM/fastwam_release/libero_uncond_2cam224_dataset_stats.json")
    check(hashlib.sha256(stats_path.read_bytes()).hexdigest() ==
          "30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638", "Dataset stats hash changed")
    action_stats = json.loads(stats_path.read_text())["action"]["default"]
    low = np.asarray(action_stats["global_min"], dtype=np.float32)
    high = np.asarray(action_stats["global_max"], dtype=np.float32)
    span = high - low
    constant = span < 1e-4
    span[constant] = 2.0
    scale = 2.0 / span
    offset = -1.0 - scale * low
    offset[constant] = -low[constant]

    transitions, metrics = {}, {}
    observations, replans, oracle_states, warm_states = 0, 0, 0, 0
    episodes_by_suite = {}
    for path in paths:
        episode = json.loads(path.read_text())
        suite, task_id, episode_id = episode["suite_name"], episode["task_id"], episode["episode_id"]
        label = f"{suite}/task{task_id}/ep{episode_id}"
        check(episode["schema_version"] == 1 and episode["success"], f"Incomplete episode {label}")
        check((episode["action_horizon"], episode["configured_replan_steps"],
               episode["action_dim"], episode["n_max"], episode["seed"]) == (32, 10, 7, 10, 42), label)
        check(episode["official_source_commit"] == "7faa71108368fbb3b6885649f112af607427a2d4", label)
        episodes_by_suite.setdefault(suite, set()).add(episode_id)
        task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
        check(task.language == episode["task_description"], f"Task description mismatch {label}")
        check((Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file).is_file(), label)
        init_path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        init_states = torch.load(init_path, map_location="cpu", weights_only=False)
        # Recorder converts tensor init states to float32 before JSON encoding.
        close(np.asarray(episode["initial_state"], dtype=np.float32),
              np.asarray(init_states[episode_id], dtype=np.float32), f"Official init state {label}")
        task_result = json.loads((root / suite / f"gpu0_task{task_id}_results.json").read_text())
        check(episode_id in task_result["success_episodes"], f"Result mismatch {label}")
        check(task_result["successes"] == task_result["total_episodes"] == 3, label)
        records = episode["replans"]
        for i, record in enumerate(records):
            replans += 1
            context = f"{label} chunk{i}"
            check(record["control_chunk_index"] == i, context)
            check(record["env_step"] == 30 + i * 10, context)
            check(record["terminated_after_chunk"] == (i == len(records) - 1), context)
            baseline = record["baseline"]
            action = np.asarray(baseline["normalized_action"], dtype=np.float32)
            noise = np.asarray(baseline["initial_noise"], dtype=np.float32)
            for value in (action, noise, np.asarray(baseline["execution_action"])):
                check(value.shape == (32, 7) and np.isfinite(value).all(), context)
            check((baseline["requested_nfe"], baseline["actual_nfe"], baseline["start_sigma"]) == (10, 10, 1.0), context)
            np.testing.assert_array_equal(noise, torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0].numpy())
            np.testing.assert_array_equal(noise, baseline["initial_flow_state"])
            u = torch.linspace(1.0, 0.0, 11)
            sigma = 5.0 * u / (1.0 + 4.0 * u)
            np.testing.assert_array_equal(baseline["timesteps"], (sigma[:-1] * 1000).bfloat16().float().numpy())
            np.testing.assert_array_equal(baseline["deltas"], (sigma[1:] - sigma[:-1]).bfloat16().float().numpy())
            denormalized = (action - offset) / scale
            denormalized[:, -1] = np.sign(-(denormalized[:, -1] * 2.0 - 1.0))
            close(baseline["execution_action"], denormalized, f"Denormalization {context}")
            count = record["num_actions_executed"]
            check(0 < count <= 10 and (count == 10 or i == len(records) - 1), context)
            np.testing.assert_array_equal(record["executed_actions"], baseline["execution_action"][:count])
            observation = (path.parent / record["observation_file"]).resolve()
            with np.load(observation, allow_pickle=False) as arrays:
                check({"image_image", "image_wrist_image", "raw_proprio", "normalized_proprio"} <= set(arrays.files), context)
                for key in ("image_image", "image_wrist_image"):
                    check(arrays[key].shape == (256, 256, 3) and np.std(arrays[key]) > 1.0, f"Observation {context}")
                check(arrays["raw_proprio"].size == arrays["normalized_proprio"].size == 8, context)
                check(all(np.isfinite(arrays[key]).all() for key in arrays.files), context)
            observations += 1
            if i:
                previous = records[i - 1]
                old_tail = np.asarray(previous["baseline"]["normalized_action"], dtype=np.float64)[previous["num_actions_executed"]:]
                difference = old_tail - action[:len(old_tail)]
                transitions[(label, i)] = difference
            oracle = record["oracle"]
            check(bool(oracle) == (i < 8), f"Oracle sample selection {context}")
            if not oracle:
                continue
            oracle_states += 1
            check(oracle["same_initial_noise"], context)
            check([r["nfe"] for r in oracle["cold"]] == list(range(1, 11)), context)
            overlap = 32
            if i:
                warm_states += 1
                prior = np.asarray(oracle["warm_prior"]["normalized_action_prior"])
                overlap = oracle["warm_prior"]["overlap"]
                check(overlap == 22, context)
                np.testing.assert_array_equal(prior[:22], records[i - 1]["baseline"]["normalized_action"][10:])
                check(np.count_nonzero(prior[22:]) == 0, context)
                check({(r["start_sigma"], r["requested_nfe"]) for r in oracle["warm"]} ==
                      {(s, n) for s in (0, .25, .5, .75, 1) for n in (2, 4, 6, 10)}, context)
                check(len(oracle["warm"]) == 20, context)
            else:
                check(not oracle["warm"], context)
            for kind in ("cold", "warm"):
                for sample in oracle[kind]:
                    candidate = np.asarray(sample["normalized_action"], dtype=np.float64)
                    check(candidate.shape == (32, 7) and np.isfinite(candidate).all(), context)
                    start_sigma = sample.get("start_sigma", 1.0)
                    nfe = sample.get("requested_nfe", sample.get("nfe"))
                    check(sample["actual_nfe"] == (0 if start_sigma == 0 else nfe), context)
                    if start_sigma == 0:
                        np.testing.assert_array_equal(candidate, prior)
                    if kind == "cold" and nfe == 10:
                        np.testing.assert_array_equal(candidate, action)
                    if kind == "warm" and start_sigma == 1:
                        np.testing.assert_array_equal(candidate, oracle["cold"][nfe - 1]["normalized_action"])
                    difference = candidate - action
                    metrics[(label, i, kind, start_sigma, nfe)] = {
                        "full_rmse": rmse(difference), "overlap_rmse": rmse(difference[:overlap]),
                        "arm_overlap_rmse": rmse(difference[:overlap, :-1]),
                        "gripper_overlap_mae": float(np.mean(np.abs(difference[:overlap, -1]))),
                    }
        check(episode["final_env_step"] == records[-1]["env_step"] + records[-1]["num_actions_executed"] - 1, label)
    check(set(episodes_by_suite) == {"libero_spatial", "libero_object", "libero_goal", "libero_10"}, "Task coverage")
    check(all(ids == {0, 1, 2} for ids in episodes_by_suite.values()), "Episode coverage")
    table = read_csv(analysis / "A_transitions.csv")
    check(len(table) == len(transitions) == 176, "A row count")
    for row in table:
        diff = transitions[(row["episode"], int(row["control_chunk_index"]))]
        close(float(row["tail_rmse"]), rmse(diff), "A tail RMSE")
        close(float(row["tail_arm_rmse"]), rmse(diff[:, :-1]), "A arm RMSE")
        close(float(row["tail_gripper_mae"]), np.abs(diff[:, -1]).mean(), "A gripper error")
        for k in (1, 2, 4, 8, 16):
            close(float(row[f"prefix_{k}_rmse"]), rmse(diff[:k]), "A prefix RMSE")
    for row in read_csv(analysis / "A_offset_summary.csv"):
        j = int(row["offset"])
        close(float(row["mean_all_rmse"]), np.mean([rmse(d[j]) for d in transitions.values()]), "A offset")
    table = read_csv(analysis / "BC_oracle_metrics.csv")
    check(len(table) == len(metrics) == 2610, "B/C row count")
    for row in table:
        key = (row["episode"], int(row["control_chunk_index"]), row["kind"], float(row["start_sigma"]), int(row["requested_nfe"]))
        for name, value in metrics[key].items():
            close(float(row[name]), value, f"B/C metric {key} {name}")
    c_table = read_csv(analysis / "C_required_nfe.csv")
    check(len(c_table) == oracle_states, "C N* population")
    for row in c_table:
        ns = [key[4] for key, values in metrics.items() if key[:3] ==
              (row["episode"], int(row["control_chunk_index"]), "cold") and values["full_rmse"] < float(row["tolerance"])]
        check(min(ns) == int(row["required_nfe"]), "C N* mismatch")
    grid = read_csv(analysis / "B_grid_summary.csv")
    check(len(grid) == 20, "B grid summary coverage")
    for row in grid:
        sigma, nfe = float(row["start_sigma"]), int(row["requested_nfe"])
        pairs = [(metrics[(key[0], key[1], "cold", 1.0, nfe)], value)
                 for key, value in metrics.items() if key[2:] == ("warm", sigma, nfe)]
        check(len(pairs) == int(row["paired_states"]) == warm_states, "B paired population")
        for region in ("overlap", "full"):
            for kind, index in (("cold", 0), ("warm", 1)):
                close(float(row[f"{kind}_{region}_rmse"]),
                      np.mean([pair[index][f"{region}_rmse"] for pair in pairs]), "B grid mean")
        close(float(row["warm_win_rate"]), np.mean([b["overlap_rmse"] < a["overlap_rmse"] for a, b in pairs]), "B grid wins")
    summary = json.loads((analysis / "summary.json").read_text())
    selected = summary["selected_comparison"]
    matched = next(row for row in grid if float(row["start_sigma"]) == selected["warm_start_sigma"] and int(row["requested_nfe"]) == selected["nfe"])
    close(selected["cold_overlap_rmse_mean"], float(matched["cold_overlap_rmse"]), "Summary cold mean")
    close(selected["warm_overlap_rmse_mean"], float(matched["warm_overlap_rmse"]), "Summary warm mean")
    for row in read_csv(analysis / "B_required_refinement.csv"):
        for kind, sigma in (("cold", 1.0), ("warm", selected["warm_start_sigma"])):
            ns = [key[4] for key, value in metrics.items() if key[:4] ==
                  (row["episode"], int(row["control_chunk_index"]), kind, sigma)
                  and value["overlap_rmse"] < float(row["tolerance"])]
            expected = min(ns) if ns else None
            actual = int(row[f"{kind}_required_nfe"]) if row[f"{kind}_required_nfe"] else None
            check(actual == expected, "B required NFE / failure coverage")
    cold_keys = {(key[0], key[1]) for key in metrics if key[2] == "cold"}
    for row in read_csv(analysis / "C_tolerance_sensitivity.csv"):
        values = [min(key[4] for key, value in metrics.items() if key[:3] == (label, chunk, "cold")
                      and value["full_rmse"] < float(row["tolerance"])) for label, chunk in cold_keys]
        for nfe in range(1, 11):
            check(values.count(nfe) == int(row[f"nfe_{nfe}_count"]), "C sensitivity histogram")
    for field, values in (("tail", [rmse(d) for d in transitions.values()]),
                          ("prefix_4", [rmse(d[:4]) for d in transitions.values()])):
        close(summary[f"mean_{field}_rmse"], np.mean(values), f"Summary {field} mean")
        close(summary[f"median_{field}_rmse"], np.median(values), f"Summary {field} median")
    check((replans, observations, oracle_states, warm_states) == (188, 188, 95, 83), "Collection counts")
    return {"status": "passed", "episodes": len(paths), "replans": replans,
            "observations": observations, "transitions": len(transitions),
            "cold_states": oracle_states, "warm_states": warm_states, "oracle_metric_rows": len(metrics),
            "checks": ["official initial states and result files", "baseline seed, schedule, shapes and finiteness",
                       "denormalization and executed baseline prefix", "all replay observations",
                       "old-tail alignment and zero suffix", "oracle grid coverage and identity controls",
                       "independent float64 A/B/C metrics and required NFE",
                       "paired grid means, win rates, B failures, C sensitivity and summary"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.input, args.analysis)
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
