"""Build verified intervention labels from existing rollouts; never run a model.

One row represents an entire upgrade schedule versus a true all-97 rollout.
Multi-plan windows are retained, but must not be used as single-plan labels.
Repeated executions of the same scene and schedule are collapsed only after
their endpoints and complete input/action/physical trajectories agree.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


AUDIT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAMES = (
    "low97_rescue_20261112_v2",
    "skill_stage_budget_20261117_v1",
    "fixed_plan4_control_20261118_v1",
    "stage_timing_shift_20261118_v1",
    "new_task_rescue_search_20261119_v1",
)
MASKS = {
    97: "1cb29bfe1cec4bf24c0e7c4054b07ba4d5188a5b4524f94d013607944cd959ed",
    165: "0ee838856939dce145f2acdf030a07fb728d74be12b9732c3bc06e1861bad684",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _summary(rows):
    labels = Counter(r["label"] for r in rows)
    return {
        "rows": len(rows),
        "independent_scenes": len({r["scene_key"] for r in rows}),
        "rescue": labels[1],
        "harm": labels[-1],
        "same_outcome": labels[0],
        "rescued_scenes": len({r["scene_key"] for r in rows if r["label"] == 1}),
        "harmed_scenes": len({r["scene_key"] for r in rows if r["label"] == -1}),
    }


def collect_pairs(source_roots=None, *, verify_input_files=True):
    """Return (compact_rows, audit_dict), raising on every integrity conflict.

    By default hashes the input NPZ files at each first intervention state, in
    addition to validating recorded prefix identities. It does not hash all
    model weights or every observation NPZ along every trajectory. Episode,
    manifest, case, schedule and canonical-pair file identities are recorded or
    checked as appropriate. No learned feature or label threshold is fitted.
    """
    roots = tuple(Path(p).resolve() for p in source_roots) if source_roots else tuple(
        AUDIT_ROOT / name for name in SOURCE_NAMES
    )
    digest_cache, json_cache, experiment_cache = {}, {}, {}
    input_files_verified = set()

    def digest(path):
        path = Path(path).resolve()
        if path not in digest_cache:
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(chunk)
            digest_cache[path] = h.hexdigest()
        return digest_cache[path]

    def read(path):
        path = Path(path).resolve()
        if path not in json_cache:
            json_cache[path] = json.loads(path.read_text())
        return json_cache[path]

    def experiment(root):
        root = Path(root).resolve()
        if root not in experiment_cache:
            manifest_path = root / "MANIFEST.json"
            manifest = read(manifest_path)
            for filename in ("CASES.json", "SCHEDULES.json"):
                path = root / filename
                expected = manifest["files"].get(str(path))
                _require(expected is not None, f"Manifest does not pin {path}")
                _require(digest(path) == expected, f"Frozen source SHA mismatch: {path}")
            cases = read(root / "CASES.json")["tasks"]
            case_map = {
                (task, int(case["case_id"])): case
                for task, task_cases in cases.items()
                for case in task_cases
            }
            experiment_cache[root] = {
                "manifest_sha256": digest(manifest_path),
                "schedules_sha256": digest(root / "SCHEDULES.json"),
                "cases": case_map,
            }
        return experiment_cache[root]

    def validate_episode(path):
        path = Path(path).resolve()
        episode = read(path)
        root = path.parents[4]
        ex = experiment(root)
        _require(episode["manifest_sha256"] == ex["manifest_sha256"],
                 f"Episode manifest mismatch: {path}")
        _require(episode["schedules_sha256"] == ex["schedules_sha256"],
                 f"Episode schedules mismatch: {path}")
        case = ex["cases"].get((episode["task"], int(episode["episode_id"])))
        _require(case == episode["case"], f"Frozen case mismatch: {path}")
        _require(digest(episode["pair_path"]) == episode["pair_sha256"],
                 f"Canonical pair SHA mismatch: {path}")
        _require(isinstance(episode["success"], bool), f"Invalid endpoint: {path}")
        _require(len(episode["plans"]) == episode["replans"], f"Plan count mismatch: {path}")
        for i, plan in enumerate(episode["plans"]):
            budget = plan["budget"]
            _require(budget in MASKS and plan["layer_calls"] == budget,
                     f"Unexpected realized budget at {path}, plan {i}")
            _require(plan["mask_sha256"] == MASKS[budget],
                     f"Unexpected budget mask at {path}, plan {i}")
            _require(plan["plan_index"] == i, f"Plan index mismatch: {path}, {i}")
        return episode

    def check_input_file(plan):
        path = Path(plan["inputs_path"]).resolve()
        _require(digest(path) == plan["inputs_sha256"], f"Input NPZ SHA mismatch: {path}")
        input_files_verified.add(str(path))

    rows, raw_rows, retained_episodes = [], [], {}
    duplicates = []
    prefix_input_checks = prefix_action_checks = prefix_physics_checks = 0
    episode_count = 0
    for root in roots:
        experiment(root)
        for path in sorted(root.glob("runs/*/search/episodes/*.json")):
            episode_count += 1
            episode = validate_episode(path)
            case = episode["case"]
            # Explicit fixed controls are not interventions, even when all high.
            if case.get("name") in ("fixed97", "fixed165"):
                continue
            high = [i for i, p in enumerate(episode["plans"]) if p["budget"] == 165]
            if not high:
                # A trigger that never fired has no observed upgrade treatment.
                continue
            if "source_control" in case:
                source = case["source_control"]
                control_path = Path(source["path"])
                _require(digest(control_path) == source["sha256"],
                         f"Pinned control SHA mismatch: {control_path}")
            else:
                index = case.get("control_index")
                if index is None:
                    index = case["control_indices"][0]
                control_path = path.parent / f"{index:04d}.json"
            baseline = validate_episode(control_path)
            _require(all(p["budget"] == 97 for p in baseline["plans"]),
                     f"Control is not true all-97: {control_path}")
            for field in ("task", "pair_sha256", "scene_seed", "H", "N", "replan_steps"):
                _require(episode[field] == baseline[field],
                         f"Pairing field {field} differs: {path} versus {control_path}")
            first = high[0]
            _require(first < len(baseline["plans"]),
                     f"Control ended before intervention state: {path}")
            has_physics = "stage_observation" in episode["plans"][first]
            _require(has_physics == ("stage_observation" in baseline["plans"][first]),
                     f"One-sided physics record: {path}")
            for i in range(first + 1):
                treated_plan, control_plan = episode["plans"][i], baseline["plans"][i]
                _require(treated_plan["input_sha256"] == control_plan["input_sha256"],
                         f"Input prefix mismatch: {path}, plan {i}")
                prefix_input_checks += 1
                if has_physics:
                    _require(treated_plan["stage_observation_sha256"] == control_plan["stage_observation_sha256"]
                             and treated_plan["stage_observation"] == control_plan["stage_observation"],
                             f"Physical prefix mismatch: {path}, plan {i}")
                    prefix_physics_checks += 1
                if i < first:
                    _require(treated_plan["budget"] == 97,
                             f"Prior treatment before first high: {path}, plan {i}")
                    _require(treated_plan["action_sha256"] == control_plan["action_sha256"]
                             and treated_plan["action"] == control_plan["action"],
                             f"Action prefix mismatch: {path}, plan {i}")
                    prefix_action_checks += 1
            if verify_input_files:
                check_input_file(episode["plans"][first])
                check_input_file(baseline["plans"][first])
            label = int(episode["success"]) - int(baseline["success"])
            row = {
                "scene_key": f"{episode['task']}:{episode['pair_sha256']}",
                "task": episode["task"],
                "source_root": root.name,
                "source_root_path": str(root),
                "control_path": str(control_path.resolve()),
                "control_sha256": digest(control_path),
                "intervention_path": str(path.resolve()),
                "intervention_sha256": digest(path),
                "pair_sha256": episode["pair_sha256"],
                "canonical_scene_id": episode["canonical_scene_id"],
                "scene_seed": episode["scene_seed"],
                "plan_index0": first,
                "high_indices0": high,
                "width_actual": len(high),
                "consecutive_window": high == list(range(first, first + len(high))),
                "baseline_success": baseline["success"],
                "intervention_success": episode["success"],
                "label": label,
                "has_physics": has_physics,
                "cold_start": first == 0,
                "current_input_sha256": episode["plans"][first]["input_sha256"],
                "current_physics_sha256": episode["plans"][first].get("stage_observation_sha256"),
                "prefix_verified": True,
                "input_npz_verified": bool(verify_input_files),
                "duplicate_sources": [],
            }
            raw_rows.append(row)
            key = row["scene_key"], tuple(high)
            if key in retained_episodes:
                retained_row, retained_episode = retained_episodes[key]
                for field in ("success", "steps", "replans", "total_layer_calls", "failure_reason"):
                    _require(retained_episode[field] == episode[field],
                             f"Repeated schedule endpoint conflict ({field}): {path}")
                for a, b in zip(retained_episode["plans"], episode["plans"]):
                    for field in ("input_sha256", "action_sha256", "stage_observation_sha256"):
                        _require(a.get(field) == b.get(field),
                                 f"Repeated schedule trajectory conflict ({field}): {path}")
                _require(retained_row["baseline_success"] == baseline["success"],
                         f"Repeated scene baseline conflict: {path}")
                source = {"source_root": root.name, "path": str(path.resolve()),
                          "sha256": digest(path), "case_name": case["name"]}
                retained_row["duplicate_sources"].append(source)
                duplicates.append({"retained_path": retained_row["intervention_path"], **source})
            else:
                retained_episodes[key] = row, episode
                rows.append(row)
    rows.sort(key=lambda r: (r["scene_key"], r["plan_index0"], r["width_actual"],
                             tuple(r["high_indices0"]), r["intervention_path"]))
    for i, row in enumerate(rows):
        row["pair_id"] = f"P{i:04d}"
        row["duplicate_sources"].sort(key=lambda r: r["path"])
    single_later = [r for r in rows if r["width_actual"] == 1 and not r["cold_start"]]
    audit = {
        "schema_version": 1,
        "source_roots": [str(root) for root in roots],
        "source_manifests": {str(root): experiment(root)["manifest_sha256"] for root in roots},
        "episode_files_read": episode_count,
        "raw_interventions": _summary(raw_rows),
        "deduplicated_interventions": _summary(rows),
        "duplicates_removed": len(duplicates),
        "duplicate_records": duplicates,
        "by_source_root_raw": {root.name: _summary([r for r in raw_rows if r["source_root"] == root.name])
                               for root in roots},
        "single_plan": _summary([r for r in rows if r["width_actual"] == 1]),
        "single_plan_after_cold_start": _summary(single_later),
        "single_plan_after_cold_start_with_physics": _summary([r for r in single_later if r["has_physics"]]),
        "single_plan_cold_start": _summary([r for r in rows if r["width_actual"] == 1 and r["cold_start"]]),
        "multi_plan_windows": _summary([r for r in rows if r["width_actual"] > 1]),
        "checks": {
            "prefix_input_sha_pairs": prefix_input_checks,
            "prefix_action_sha_and_array_pairs": prefix_action_checks,
            "prefix_physics_sha_and_object_pairs": prefix_physics_checks,
            "current_input_npz_files_verified": len(input_files_verified),
            "conflicts": 0,
        },
        "limits": [
            "Labels compare complete treatment schedules against all-97 continuations; multi-plan labels are not single-plan labels.",
            "Only tested upgrade positions have labels. Untested plans are unknown, not negative.",
            "Episode success, later states, high-budget actions and outcome-dependent timings are labels/diagnostics, not free pre-decision features.",
            "Split and weight by scene_key; repeated plans/windows from one scene are not independent samples.",
            "Retrospective scene/window selection and early stopping in the old search prevent population calibration or SR claims.",
            "The low97_v2 episodes lack plan-level physical observations; absence is not a no-contact label.",
            "Input NPZ verification covers first-intervention files; prefix matching uses recorded hashes and saved arrays, not every prefix NPZ file.",
        ],
    }
    return rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional destination for rows and audit JSON")
    parser.add_argument("--skip-input-file-hashes", action="store_true")
    args = parser.parse_args()
    rows, audit = collect_pairs(verify_input_files=not args.skip_input_file_hashes)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"rows": rows, "audit": audit}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: audit[k] for k in ("raw_interventions", "deduplicated_interventions",
          "duplicates_removed", "single_plan_after_cold_start_with_physics", "checks")},
          ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
