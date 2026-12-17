"""Independent raw-tensor and coverage checks for the multi-task follow-up."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch


def error(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2)))


def same(a, b):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def schedule(nfe, start):
    # Independently reconstruct the released shifted-flow rule and bf16 casts.
    u0 = start / (5.0 - 4.0 * start)
    u = torch.linspace(u0, 0.0, nfe + 1, dtype=torch.float32)
    sigma = 5.0 * u / (1.0 + 4.0 * u)
    return ((1000.0 * sigma[:-1]).bfloat16().float().numpy(),
            (sigma[1:] - sigma[:-1]).bfloat16().float().numpy())


def save_manifest(pilot, run, analysis):
    root = Path(__file__).resolve().parents[2]
    frozen = analysis.parent / "analysis_source"
    source_paths = [root / "experiments/libero" / name for name in (
        "analyze_followup_refinement_audit.py", "verify_followup_refinement_audit.py",
        "followup_refinement_audit.py", "analyze_adaptive_refinement_audit.py",
        "adaptive_refinement_audit.py",
    )]
    records = []
    for source in source_paths:
        target = frozen / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert target.read_bytes() == source.read_bytes(), f"Frozen source differs: {target}"
        else:
            shutil.copy2(source, target)
        records.append(dict(kind="analysis_source", path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    for input_root in (pilot, run / "expansion"):
        for path in sorted((input_root / "adaptive_refinement_audit/episodes").glob("*.json")):
            records.append(dict(kind="input_episode", path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for path in sorted((run / "matched/states").glob("*.json")):
        records.append(dict(kind="input_matched_state", path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for path in sorted(analysis.iterdir()):
        if path.is_file() and path.name != "analysis_manifest.json":
            records.append(dict(kind="artifact", path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (analysis / "analysis_manifest.json").write_text(json.dumps(dict(
        schema_version=1, files=records,
        notes="Per-state JSON contains the SHA256 of its exact saved observation; frozen inference source has its own SOURCE_MANIFEST.json.",
    ), indent=2) + "\n")


def verify(pilot, run, analysis):
    episodes, states, expected = {}, {}, set()
    baselines = transitions = oracle_states = 0
    success_counts, episode_counts = Counter(), Counter()
    for root in (pilot, run / "expansion"):
        for path in sorted((root / "adaptive_refinement_audit/episodes").glob("*.json")):
            ep = json.loads(path.read_text())
            key = ep["suite_name"], ep["task_id"], ep["episode_id"]
            assert key not in episodes
            episodes[key] = ep
            task_key = key[:2]
            episode_counts[task_key] += 1
            success_counts[task_key] += bool(ep["success"])
            assert (ep["action_horizon"], ep["action_dim"], ep["configured_replan_steps"], ep["n_max"]) == (32, 7, 10, 10)
            assert ep["official_source_commit"] == "7faa71108368fbb3b6885649f112af607427a2d4"
            for index, current in enumerate(ep["replans"]):
                baselines += 1
                assert current["control_chunk_index"] == index
                base = current["baseline"]
                assert base["actual_nfe"] == base["requested_nfe"] == 10
                assert base["start_sigma"] == 1.0
                time, delta = schedule(10, 1.0)
                same(base["timesteps"], time)
                same(base["deltas"], delta)
                assert np.asarray(base["normalized_action"]).shape == (32, 7)
                assert np.isfinite(base["normalized_action"]).all()
                executed = current["num_actions_executed"]
                same(current["executed_actions"], base["execution_action"][:executed])
                same(base["initial_flow_state"], base["initial_noise"])
                if index:
                    transitions += 1
                    previous = ep["replans"][index - 1]
                    assert current["env_step"] == previous["env_step"] + previous["num_actions_executed"]
                oracle = current.get("oracle")
                if oracle is None:
                    assert index >= 8
                    continue
                oracle_states += 1
                assert index < 8 and oracle["same_initial_noise"]
                assert sorted(row["nfe"] for row in oracle["cold"]) == list(range(1, 11))
                same(next(row["normalized_action"] for row in oracle["cold"] if row["nfe"] == 10), base["normalized_action"])
                if index == 0:
                    assert not oracle["warm"]
                    continue
                state_id = f"{ep['suite_name']}_task{ep['task_id']:02d}_episode{ep['episode_id']:03d}_chunk{index:04d}"
                tail = np.asarray(previous["baseline"]["normalized_action"], dtype=np.float32)[previous["num_actions_executed"]:]
                prior = np.zeros((32, 7), dtype=np.float32)
                prior[:len(tail)] = tail
                same(oracle["warm_prior"]["normalized_action_prior"], prior)
                expected.add(state_id)
                states[state_id] = dict(ep=ep, current=current, prior=prior, observation=(path.parent / current["observation_file"]).resolve())
    assert set(episode_counts) == {(suite, task) for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial") for task in (0, 1, 2)}
    assert all(count >= 3 for count in success_counts.values()), dict(success_counts)
    paths = sorted((run / "matched/states").glob("*.json"))
    assert {path.stem for path in paths} == expected
    donor_counts = Counter()
    checked_predictions = 0
    replay_drifts = []
    raw_distances = {}
    for path in paths:
        payload = json.loads(path.read_text())
        focal, donor = states[path.stem], states[payload["donor_state_id"]]
        donor_counts[payload["donor_state_id"]] += 1
        assert (focal["ep"]["suite_name"], focal["ep"]["task_id"]) == (donor["ep"]["suite_name"], donor["ep"]["task_id"])
        assert focal["ep"]["episode_id"] != donor["ep"]["episode_id"]
        assert focal["current"]["control_chunk_index"] != donor["current"]["control_chunk_index"]
        same(payload["priors"]["true"], focal["prior"])
        same(payload["priors"]["shuffled"], donor["prior"])
        same(payload["priors"]["zero"], np.zeros((32, 7)))
        assert payload["observation_file_sha256"] == hashlib.sha256(focal["observation"].read_bytes()).hexdigest()
        reference = np.asarray(payload["reference"]["normalized_action"], dtype=np.float64)
        drift = error(reference, focal["current"]["baseline"]["normalized_action"])
        assert abs(drift - payload["saved_reference_rmse"]) < 1e-10
        assert drift <= 0.001
        replay_drifts.append(drift)
        noise = np.asarray(focal["current"]["baseline"]["initial_noise"], dtype=np.float32).reshape(32, 7)
        overlap = payload["overlap"]
        assert overlap == 22
        assert abs(error(focal["prior"][:overlap], reference[:overlap]) - payload["prior_staleness_overlap_rmse"]) < 1e-10
        for nfe in (2, 4):
            for kind in ("true", "shuffled", "zero", "cold"):
                prediction = payload["predictions"][str(nfe)][kind]
                sample = prediction["sampling"]
                sigma = 1.0 if kind == "cold" else 0.75
                assert sample["start_sigma"] == sigma
                assert sample["requested_nfe"] == sample["actual_nfe"] == nfe
                time, delta = schedule(nfe, sigma)
                same(sample["timesteps"], time)
                same(sample["deltas"], delta)
                same(np.asarray(sample["initial_noise"]).reshape(32, 7), noise)
                prior = np.zeros((32, 7), dtype=np.float32) if kind == "cold" else np.asarray(payload["priors"][kind], dtype=np.float32)
                same(np.asarray(sample["initial_flow_state"]).reshape(32, 7), (1.0 - sigma) * prior + sigma * noise)
                action = np.asarray(prediction["normalized_action"], dtype=np.float64)
                assert action.shape == (32, 7) and np.isfinite(action).all()
                metric = next(m for m in payload["metrics"] if (m["kind"], m["nfe"]) == (kind, nfe))
                assert abs(metric["overlap_rmse"] - error(action[:overlap], reference[:overlap])) < 1e-10
                assert abs(metric["full_rmse"] - error(action, reference)) < 1e-10
                assert abs(metric["arm_overlap_rmse"] - error(action[:overlap, :-1], reference[:overlap, :-1])) < 1e-10
                assert abs(metric["gripper_overlap_mae"] - np.abs(action[:overlap, -1] - reference[:overlap, -1]).mean()) < 1e-7
                checked_predictions += 1
                raw_distances[(path.stem, nfe, kind)] = error(action[:overlap], reference[:overlap])
    assert set(donor_counts) == expected and set(donor_counts.values()) == {1}
    manifest = json.loads((run / "matched/donor_manifest.json").read_text())
    assert set(manifest["states"]) == expected
    summary = json.loads((analysis / "summary.json").read_text())
    assert summary["coverage"]["tasks"] == 12
    assert summary["coverage"]["episodes"] == len(episodes)
    assert summary["coverage"]["transitions"] == transitions
    assert summary["coverage"]["oracle_states"] == oracle_states
    assert summary["coverage"]["matched_states"] == len(expected)
    with (analysis / "D_per_state.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * len(expected)
    for row in rows:
        for kind in ("true", "shuffled", "zero", "cold"):
            assert abs(float(row[f"{kind}_overlap_rmse"]) - raw_distances[(row["state_id"], int(row["nfe"]), kind)]) < 1e-10
    for nfe in (2, 4):
        selected = [row for row in rows if int(row["nfe"]) == nfe]
        global_row = next(row for row in summary["D"] if row["scope"] == "global" and row["nfe"] == nfe)
        for kind in ("true", "shuffled", "zero", "cold"):
            assert abs(global_row[f"{kind}_overlap_rmse"] - np.mean([float(row[f"{kind}_overlap_rmse"]) for row in selected])) < 1e-10
        both = [float(row["true_overlap_rmse"]) < min(float(row["zero_overlap_rmse"]), float(row["shuffled_overlap_rmse"])) for row in selected]
        assert abs(global_row["true_beats_both_rate"] - np.mean(both)) < 1e-12
    with (analysis / "A_transitions.csv").open() as stream:
        a_rows = list(csv.DictReader(stream))
    assert len(a_rows) == transitions
    for row in a_rows:
        ep = episodes[(row["suite_name"], int(row["task_id"]), int(row["episode_id"]))]
        index = int(row["control_chunk_index"])
        previous, current = ep["replans"][index - 1:index + 1]
        old = np.asarray(previous["baseline"]["normalized_action"])[previous["num_actions_executed"]:]
        new = np.asarray(current["baseline"]["normalized_action"])[:len(old)]
        assert abs(float(row["tail_rmse"]) - error(old, new)) < 1e-7
        assert abs(float(row["prefix_4_rmse"]) - error(old[:4], new[:4])) < 1e-7
    with (analysis / "B_per_state.csv").open() as stream:
        b_rows = list(csv.DictReader(stream))
    assert len(b_rows) == 2 * len(expected)
    for row in b_rows:
        ep = episodes[(row["suite_name"], int(row["task_id"]), int(row["episode_id"]))]
        current = ep["replans"][int(row["control_chunk_index"])]
        oracle, nfe = current["oracle"], int(row["nfe"])
        cold = next(sample for sample in oracle["cold"] if sample["nfe"] == nfe)
        warm = next(sample for sample in oracle["warm"] if sample["requested_nfe"] == nfe and sample["start_sigma"] == 0.75)
        reference = np.asarray(current["baseline"]["normalized_action"])
        for kind, sample in (("cold", cold), ("warm", warm)):
            action = np.asarray(sample["normalized_action"])
            assert abs(float(row[f"{kind}_overlap"]) - error(action[:22], reference[:22])) < 1e-7
            assert abs(float(row[f"{kind}_full"]) - error(action, reference)) < 1e-7
    # Recompute C from raw actions in float64, independently of analyzer helpers.
    with (analysis / "C_per_state.csv").open() as stream:
        star_rows = list(csv.DictReader(stream))
    assert len(star_rows) == oracle_states * 4
    for row in star_rows:
        ep = episodes[(row["suite_name"], int(row["task_id"]), int(row["episode_id"]))]
        current = ep["replans"][int(row["control_chunk_index"])]
        candidates = [sample["nfe"] for sample in current["oracle"]["cold"] if error(sample["normalized_action"], current["baseline"]["normalized_action"]) < float(row["tolerance"])]
        assert int(row["required_nfe"]) == min(candidates)
    result = dict(passed=True, episodes=len(episodes), tasks=12, baselines=baselines,
                  transitions=transitions, oracle_states=oracle_states, matched_states=len(expected),
                  matched_and_cold_predictions_checked=checked_predictions,
                  donor_permutation_valid=True, all_tasks_have_three_successes=True,
                  max_saved_reference_rmse=max(replay_drifts), all_schedules_and_initial_states_exact=True,
                  all_environment_actions_are_full_nfe_baseline=True, required_nfe_rows_checked=len(star_rows),
                  A_transition_metrics_checked=len(a_rows), B_paired_metrics_checked=len(b_rows))
    (analysis / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    save_manifest(pilot, run, analysis)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    args = parser.parse_args()
    verify(args.pilot, args.run, args.analysis)
