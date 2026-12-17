"""Stage-separated aggregation, fitting and held-out dynamic-budget evaluation.

fit reads DEVELOPMENT arrays only and rejects test rows. evaluate never fits,
changes candidates, standardizes anew, or tunes a test cost penalty. Test-label
oracles and hindsight baselines are explicitly diagnostic and non-deployable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

import budget_selectors as bs

ROOT = Path(__file__).resolve().parent
SEED = 20261103
MOTION_NAMES = ["joint_step_rms8", "joint_net_rms8", "joint_range_rms8", "joint_temporal_std_rms8",
                "left_gripper_range8", "right_gripper_range8", "left_gripper_net8", "right_gripper_net8"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def contract():
    return dict(
        decision_point="After step0 all30 and step1 first3 action layers; before every candidate-specific suffix.",
        decision_available=True, task_id_in_features=False, reference_action_in_features=False,
        input=[f"proprio_{i}" for i in range(14)],
        prefix=[f"probe19_{i}" for i in range(19)] + MOTION_NAMES,
        world=[f"fixed_world_stat_{i}" for i in range(960)],
        motion="prefix[19]: step0 clean0 joint_step_rms8, normalized joint coordinates; not physical end-effector displacement.",
        standardization="Fit only on train; refit separately in each train task-group CV fold.")


def task(row):
    # These labels must be corrected semantic identities, not old episode blocks.
    return str(row.get("task_name", row.get("task_index")))


def episode(row):
    return str(row.get("episode_id", row.get("episode_index")))


def state_key(row):
    return str(row["state_id"]) if "state_id" in row else f"{row['split']}:{row['id']}"


def check_states(states, allowed_splits):
    if not states or any(row["split"] not in allowed_splits for row in states):
        raise ValueError("Unexpected or empty split; fit must never read test rows")
    keys, observation_ids, episode_splits = set(), {}, {}
    for row in states:
        key = state_key(row)
        if key in keys or task(row) == "None" or episode(row) == "None":
            raise ValueError("Duplicate state or missing task/episode identity")
        keys.add(key)
        ep = (task(row), episode(row))
        if ep in episode_splits and episode_splits[ep] != row["split"]:
            raise ValueError("Episode leakage across splits")
        episode_splits[ep] = row["split"]
        digest = row.get("input_sha256", row.get("observation_sha256"))
        if digest:
            if digest in observation_ids and observation_ids[digest] != row["split"]:
                raise ValueError("Observation leakage across splits")
            observation_ids[digest] = row["split"]


def dataset_identity(directory):
    return {name: sha(Path(directory) / name) for name in ("DATASET.json", "DATASET.npz")}


def load_dataset(directory, allowed_splits):
    directory = Path(directory)
    meta = read(directory / "DATASET.json")
    if meta.get("schema_version") != 1:
        raise ValueError("Unsupported dataset schema")
    if meta.get("arrays_sha256") != sha(directory / "DATASET.npz"):
        raise ValueError("Dataset array hash mismatch")
    check_states(meta["states"], allowed_splits)
    with np.load(directory / "DATASET.npz", allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    n, a = len(meta["states"]), len(meta["candidate_names"])
    for key in ("rmse8", "rmse32", "calls"):
        if arrays[key].shape != (n, a) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid dataset array: {key}")
    if (arrays["rmse8"] < 0).any() or (arrays["rmse32"] < 0).any():
        raise ValueError("Negative RMSE")
    costs = arrays["calls"][0]
    if not np.array_equal(costs, costs.astype(np.int64)) or not np.all(arrays["calls"] == costs):
        raise ValueError("Static candidate schedules must have fixed integer actual calls; histogram controls depend on this")
    for key in ("input", "prefix", "world"):
        if arrays[key].shape != (n, len(meta["feature_contract"][key])) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid feature group: {key}")
    if arrays["motion"].shape != (n,) or not np.isfinite(arrays["motion"]).all():
        raise ValueError("Invalid motion feature")
    if meta["feature_contract"].get("decision_available") is not True:
        raise ValueError("Features are not certified available at the decision prefix")
    return meta, arrays


def aggregate(root, splits, output):
    root, output = Path(root).resolve(), Path(output)
    if (output / "DATASET.json").exists():
        raise ValueError("Refusing to overwrite an aggregated dataset")
    if any(s.startswith("test") for s in splits) and any(s in ("train", "validation") for s in splits):
        raise ValueError("Development and test datasets must be aggregated separately")
    cohort = read(root / "COHORT.json")
    rows = cohort["rows"] if isinstance(cohort, dict) else cohort
    rows = [row for row in rows if row["split"] in splits and row.get("evaluation_role") != "reproduction_gate"]
    rows.sort(key=lambda row: (row["split"], int(row["id"])))
    check_states(rows, set(splits))
    bank = read(root / "SCHEDULES.json")
    arms = bank["arms"]
    if isinstance(arms, dict):
        arms = [dict(value, name=name) for name, value in arms.items()]
    names = [arm["name"] for arm in arms]
    expected_calls = np.asarray([arm["calls"] for arm in arms], dtype=np.int64)
    expected_steps = np.asarray([(~np.asarray(arm["mask"], bool)).sum(axis=1) for arm in arms])
    groups = bank["policy_groups"]
    source = {str(root / name): sha(root / name) for name in ("MANIFEST.json", "COHORT.json", "SCHEDULES.json", "runtime_features.py")}
    collected = {key: [] for key in ("rmse8", "rmse32", "calls", "input", "prefix", "world", "motion")}
    states, dynamic_receipts = [], []
    for row in rows:
        directory = root / "collected" / row["split"] / f"{int(row['id']):05d}"
        receipt, state = read(directory / "COMPLETE.json"), read(directory / "STATE.json")
        for filename, expected in receipt["files"].items():
            if sha(directory / filename) != expected:
                raise ValueError(f"Collection receipt mismatch: {directory / filename}")
        for key, name in (("manifest_sha256", "MANIFEST.json"), ("cohort_sha256", "COHORT.json"),
                          ("schedules_sha256", "SCHEDULES.json")):
            if receipt.get(key) != source[str(root / name)]:
                raise ValueError(f"Collection identity mismatch: {key}")
        if state["input"] != row:
            raise ValueError("Collected state does not match cohort")
        if receipt.get("runtime_features_sha256") != source[str(root / "runtime_features.py")]:
            raise ValueError("Feature executable identity mismatch")
        if receipt.get("input_sha256") != row["observation_sha256"] or sha(row["file"]) != row["observation_sha256"]:
            raise ValueError("Observation identity mismatch")
        if state.get("decision_cutoff") != dict(step=1, layer=2, zero_based=True, executed_blocks=33):
            raise ValueError("Unexpected feature decision cutoff")
        if state.get("decisions_before_error_computation") is not True:
            raise ValueError("Decisions did not precede error computation")
        for filename, expected in state["runtime_files"].items():
            if sha(filename) != expected:
                raise ValueError("Runtime receipt mismatch")
        for filename in ("COMPLETE.json", "STATE.json", "arrays.npz"):
            source[str(directory / filename)] = sha(directory / filename)
        with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
            if arrays["arm_names"].tolist() != names:
                raise ValueError("Candidate order mismatch")
            actions, reference = arrays["actions"], arrays["reference"]
            if actions.shape != (len(names), 32, 14) or reference.shape != (32, 14):
                raise ValueError("Unexpected action dimensions")
            if not np.isfinite(actions).all() or not np.isfinite(reference).all():
                raise ValueError("Non-finite actions")
            if "full" in names and not np.array_equal(actions[names.index("full")], reference):
                raise ValueError("Full arm differs from native reference")
            if not np.array_equal(arrays["calls"], expected_calls) or not np.array_equal(arrays["per_step_calls"], expected_steps):
                raise ValueError("Actual layer calls do not match masks")
            if int(arrays["prefix_calls"]) != 33 or state["prefix_calls"] != 33:
                raise ValueError("Shared prefix must execute 33 action blocks")
            if not np.array_equal(arrays["suffix_calls"] + 33, expected_calls):
                raise ValueError("Suffix calls do not include the shared prefix correctly")
            for feature_name, expected_hash in state["feature_sha256"].items():
                if hashlib.sha256(arrays[feature_name].tobytes()).hexdigest() != expected_hash:
                    raise ValueError("Feature array hash mismatch")
            difference = actions.astype(np.float64) - reference.astype(np.float64)[None]
            for key, count in (("rmse8", 8), ("rmse32", 32)):
                metric = np.sqrt(np.mean(difference[:, :count] ** 2, axis=(1, 2)))
                if not np.allclose(metric, arrays[key], rtol=1e-12, atol=1e-14):
                    raise ValueError("Saved metric differs from recomputed actions")
                collected[key].append(metric)
            collected["calls"].append(arrays["calls"].copy())
            collected["input"].append(arrays["feature_proprio"].copy())
            collected["prefix"].append(np.concatenate([arrays["feature_probe19"], arrays["feature_coarse_motion"]]))
            collected["world"].append(arrays["feature_world960"].copy())
            collected["motion"].append(float(arrays["feature_coarse_motion"][0]))
            if row["split"].startswith("test"):
                decisions = state.get("dynamic_decisions", [])
                expected = {(method, target) for method in bs.METHODS for target in bs.TARGETS}
                if {(v["method"], int(v["target"])) for v in decisions} != expected or len(decisions) != len(expected):
                    raise ValueError("Missing dynamic replay decisions")
                if receipt.get("phase") != "test_unseen" or not receipt.get("fit_sha256") or not receipt.get("fit_receipt_sha256"):
                    raise ValueError("Test collection did not use a frozen fit")
                for d_index, decision in enumerate(decisions):
                    arm = names.index(decision["arm_name"])
                    digest = hashlib.sha256(actions[arm].tobytes(order="C")).hexdigest()
                    if not decision["independent_exact"] or decision["calls"] != int(expected_calls[arm]):
                        raise ValueError("Dynamic replay did not match independent arm")
                    if decision["prefix_calls"] != 33 or decision["suffix_calls"] + 33 != decision["calls"]:
                        raise ValueError("Dynamic calls do not include the prefix correctly")
                    if (arrays["dynamic_methods"][d_index] != decision["method"] or
                        int(arrays["dynamic_targets"][d_index]) != decision["target"] or
                        arrays["dynamic_arm_names"][d_index] != decision["arm_name"] or
                        int(arrays["dynamic_calls"][d_index]) != decision["calls"] or
                        not np.array_equal(arrays["dynamic_actions"][d_index], actions[arm])):
                        raise ValueError("Dynamic replay arrays differ from independent actions or decision receipt")
                    if decision["action_sha256"] != digest:
                        raise ValueError("Dynamic action hash mismatch")
                dynamic_receipts.append(dict(state_id=state_key(row), decisions=decisions,
                    fit_sha256=receipt["fit_sha256"], fit_receipt_sha256=receipt["fit_receipt_sha256"]))
            elif state.get("dynamic_decisions") or receipt.get("fit_sha256") or receipt.get("phase") != "development":
                raise ValueError("Development collection unexpectedly consumed a frozen selector")
        states.append(dict(row, state_id=state_key(row)))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "DATASET.npz", **{key: np.asarray(value) for key, value in collected.items()})
    meta = dict(schema_version=1, states=states, candidate_names=names, policy_groups=groups,
                reference_candidate=bank.get("reference_candidate", "global50"), feature_contract=contract(),
                candidate_source_sha256=source[str(root / "SCHEDULES.json")],
                runtime_features_sha256=source[str(root / "runtime_features.py")],
                source_hashes=source, arrays_sha256=sha(output / "DATASET.npz"),
                dynamic_replay_receipts=dynamic_receipts, sr_measured=False, deployment_latency_measured=False)
    dump(output / "DATASET.json", meta)
    load_dataset(output, set(splits))
    print("AGGREGATED", len(states), str(output), flush=True)


def fit_development(dataset, output):
    output = Path(output)
    if (output / "FIT.json").exists() or (output / "FIT_COMPLETE.json").exists():
        raise ValueError("Refusing to overwrite a frozen fit")
    meta, data = load_dataset(dataset, {"train", "validation"})
    train = np.asarray([r["split"] == "train" for r in meta["states"]])
    validation = ~train
    if not train.any() or not validation.any():
        raise ValueError("Need both training and validation states")
    tasks = np.asarray([task(r) for r in meta["states"]])
    names, costs = meta["candidate_names"], data["calls"][0]
    selected, representative_selection = [], {}
    for cost_text, candidates in sorted(meta["policy_groups"].items(), key=lambda item: int(item[0])):
        indices = [names.index(name) for name in candidates]
        if any(costs[i] != int(cost_text) for i in indices):
            raise ValueError("Representative group mixes costs")
        values = {names[i]: float(data["rmse8"][validation, i].mean()) for i in indices}
        chosen = min(indices, key=lambda i: (values[names[i]], names[i]))
        selected.append(chosen)
        representative_selection[cost_text] = dict(selected=names[chosen], validation_mean_rmse_by_candidate=values,
                                                   rule="Lowest validation mean RMSE8, name ascending for exact ties; shared by all policies.")
    selected_costs = costs[selected].astype(int)
    if selected_costs.tolist() != [124, 138, 165]:
        raise ValueError("Expected the preregistered 124/138/165 candidate bank")
    errors = data["rmse8"][:, selected]
    reference = data["rmse8"][:, names.index(meta["reference_candidate"])]
    gains = reference[:, None] - errors
    models, cv, configs = {}, {}, {}
    for method in bs.FEATURE_GROUPS:
        x = bs.feature_matrix(data, method)
        alpha, folds = bs.select_alpha_group_cv(x[train], gains[train], tasks[train])
        models[method] = bs.ridge_fit(x[train], gains[train], alpha)
        cv[method] = folds
        predicted = bs.ridge_predict(models[method], x[validation])
        configs[method] = {str(target): bs.tune_penalty(predicted, errors[validation], selected_costs, target)
                           for target in bs.TARGETS}
    configs["motion_gate"] = {str(target): bs.tune_motion_gate(data["motion"][validation], errors[validation], selected_costs, target)
                              for target in bs.TARGETS}
    baselines = {}
    for target in bs.TARGETS:
        eligible = np.flatnonzero(selected_costs <= target)
        best = min(eligible, key=lambda i: (float(errors[validation, i].mean()), int(selected_costs[i]), int(i)))
        baselines[str(target)] = dict(
            best_static=dict(index=int(best), name=names[selected[best]], calls=int(selected_costs[best]),
                             validation_mean_rmse=float(errors[validation, best].mean()), fit_scope="validation_only"),
            state_blind_mixture=dict(bs.optimal_state_blind(errors[validation], selected_costs, target), fit_scope="validation_only"))
    result = dict(schema_version=1, test_accessed=False, candidate_names=[names[i] for i in selected],
                  candidate_costs=selected_costs.tolist(), all_candidate_names=names,
                  reference_candidate=meta["reference_candidate"], representative_selection=representative_selection,
                  target_definition="RMSE8(reference Global50) minus RMSE8(candidate); positive is candidate improvement; no monotonic-cost constraint.",
                  methods=list(bs.METHODS), targets=list(bs.TARGETS), models=models, cv=cv, policy_configs=configs,
                  baselines=baselines, feature_contract=meta["feature_contract"], feature_contract_sha256=object_sha(meta["feature_contract"]),
                  candidate_source_sha256=meta["candidate_source_sha256"], runtime_features_sha256=meta.get("runtime_features_sha256"),
                  development_dataset_sha256=dataset_identity(dataset), development_states=meta["states"],
                  development_dataset_path=str(Path(dataset).resolve()),
                  development_counts=dict(train=int(train.sum()), validation=int(validation.sum()), train_tasks=len(set(tasks[train]))),
                  source_hashes={str(Path(__file__).resolve()): sha(__file__), str(Path(bs.__file__).resolve()): sha(bs.__file__)},
                  selection_scope="All representatives and validation penalties shared and frozen before test collection. World feature family and weight-based candidate bank were motivated by previous exploratory evidence.",
                  sr_measured=False, deployment_latency_measured=False)
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "FIT.json", result)
    receipt = {key: result[key] for key in ("schema_version", "test_accessed", "development_dataset_sha256", "feature_contract_sha256", "candidate_source_sha256")}
    receipt["files"] = {"FIT.json": sha(output / "FIT.json")}
    dump(output / "FIT_COMPLETE.json", receipt)
    bs.load_frozen_fit(output)
    print("FIT_FROZEN", str(output), receipt["files"]["FIT.json"], flush=True)
    return result


def task_episode_mean(values, states):
    values = np.asarray(values)
    task_values = []
    for name in sorted({task(r) for r in states}):
        episodes = sorted({episode(r) for r in states if task(r) == name})
        task_values.append(np.mean([values[[i for i, r in enumerate(states) if task(r) == name and episode(r) == ep]].mean()
                                    for ep in episodes]))
    return float(np.mean(task_values))


def paired_bootstrap(delta, states, repetitions=1000):
    delta = np.asarray(delta, dtype=float)
    tasks = sorted({task(r) for r in states})
    blocks = []
    for name in tasks:
        episodes = sorted({episode(r) for r in states if task(r) == name})
        blocks.append(np.asarray([delta[[i for i, r in enumerate(states) if task(r) == name and episode(r) == ep]].mean()
                                  for ep in episodes]))
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(repetitions):
        sampled = rng.integers(len(blocks), size=len(blocks))
        draws.append(np.mean([blocks[k][rng.integers(len(blocks[k]), size=len(blocks[k]))].mean() for k in sampled]))
    return dict(task_episode_macro_delta=task_episode_mean(delta, states),
                exploratory_interval95=np.quantile(draws, [0.025, 0.975]).tolist(),
                tasks=len(tasks), episodes=sum(map(len, blocks)), repetitions=repetitions,
                scope="Paired task then episode bootstrap; states within an episode are kept together. Few held-out tasks and multiple comparisons prevent confirmatory significance claims.")


def summarize(errors, choices, costs, states, target=None):
    values = errors[np.arange(len(errors)), choices]
    selected_costs = costs[choices]
    result = dict(states=len(values), mean_rmse=float(values.mean()), median_rmse=float(np.median(values)),
                  p90_rmse=float(np.quantile(values, .90)), p95_rmse=float(np.quantile(values, .95)), max_rmse=float(values.max()),
                  task_episode_macro_rmse=task_episode_mean(values, states), mean_calls=float(selected_costs.mean()),
                  total_calls=int(selected_costs.sum()), histogram=np.bincount(choices, minlength=len(costs)).tolist(),
                  per_task={name: float(values[[task(r) == name for r in states]].mean()) for name in sorted({task(r) for r in states})})
    if target is not None:
        result.update(target=int(target), actual_cost_drift=float(selected_costs.mean() - target),
                      actual_cost_within_target=bool(selected_costs.mean() <= target + 1e-10))
    return result


def random_histogram_controls(errors, choices, costs, states, repetitions=1000):
    selected = errors[np.arange(len(errors)), choices]
    task_names = np.asarray([task(r) for r in states])
    result = {}
    for within_task in (False, True):
        groups = [np.flatnonzero(task_names == name) for name in sorted(set(task_names))] if within_task else [np.arange(len(states))]
        expected = np.empty(len(states))
        for indices in groups:
            p = np.bincount(choices[indices], minlength=errors.shape[1]) / len(indices)
            expected[indices] = errors[indices] @ p
        rng = np.random.default_rng(SEED + int(within_task))
        means = []
        for _ in range(repetitions):
            permuted = choices.copy()
            for indices in groups:
                permuted[indices] = rng.permutation(choices[indices])
            assert np.array_equal(np.bincount(permuted, minlength=len(costs)), np.bincount(choices, minlength=len(costs)))
            assert costs[permuted].sum() == costs[choices].sum()
            means.append(float(errors[np.arange(len(errors)), permuted].mean()))
        result["within_task" if within_task else "global"] = dict(
            expected_mean_rmse=float(expected.mean()), assignment_mean_interval95=np.quantile(means, [.025, .975]).tolist(),
            selected_minus_expected_mean=float(np.mean(selected - expected)),
            paired_difference=paired_bootstrap(selected - expected, states), repetitions=repetitions,
            fixed_total_calls=int(costs[choices].sum()), fixed_histogram=np.bincount(choices, minlength=len(costs)).tolist(),
            scope="Permute the already-frozen policy's test choices; exact same arm histogram and calls. Assignment interval describes random allocations, not deployment or independent-sample uncertainty.")
    return result


def evaluate_test(dataset, fit_dir, output):
    output = Path(output)
    if (output / "COMPLETE.json").exists():
        raise ValueError("Refusing to overwrite completed test analysis")
    fit = bs.load_frozen_fit(fit_dir)
    meta, data = load_dataset(dataset, {"test", "test_unseen"})
    if object_sha(meta["feature_contract"]) != fit["feature_contract_sha256"] or meta["candidate_source_sha256"] != fit["candidate_source_sha256"]:
        raise ValueError("Development/test feature or candidate identity mismatch")
    development = fit["development_states"]
    if {task(r) for r in development} & {task(r) for r in meta["states"]}:
        raise ValueError("Held-out-task test overlaps development tasks")
    known_hashes = {r.get("input_sha256", r.get("observation_sha256")) for r in development} - {None}
    if known_hashes & {r.get("input_sha256", r.get("observation_sha256")) for r in meta["states"]}:
        raise ValueError("Test input appears in development")
    states, names = meta["states"], meta["candidate_names"]
    selected = [names.index(name) for name in fit["candidate_names"]]
    errors, errors32 = data["rmse8"][:, selected], data["rmse32"][:, selected]
    costs = np.asarray(fit["candidate_costs"], dtype=int)
    if not np.array_equal(data["calls"][0, selected], costs):
        raise ValueError("Test candidate costs changed")
    choices, summaries, metrics32 = {}, {}, {}
    for method in bs.METHODS:
        for target in bs.TARGETS:
            key = f"{method}@{target}"
            # Match the actual prefix-time one-row prediction path exactly;
            # batched BLAS can differ at a decision boundary by a few ULPs.
            ix = np.asarray([fit["candidate_names"].index(bs.predict_one(fit,
                {group: data[group][i] for group in ("input", "prefix", "world", "motion")}, method, target))
                for i in range(len(states))], dtype=int)
            choices[key] = ix
            summaries[key] = summarize(errors, ix, costs, states, target)
            summaries[key]["same_histogram_random"] = random_histogram_controls(errors, ix, costs, states)
            metrics32[key] = summarize(errors32, ix, costs, states, target)
    replay = {r["state_id"]: r["decisions"] for r in meta.get("dynamic_replay_receipts", [])}
    if len(replay) != len(states):
        raise ValueError("Test requires prefix-to-suffix dynamic replay receipts for every state")
    for record in meta["dynamic_replay_receipts"]:
        if record["fit_sha256"] != sha(Path(fit_dir) / "FIT.json") or record["fit_receipt_sha256"] != sha(Path(fit_dir) / "FIT_COMPLETE.json"):
            raise ValueError("Test was collected using a different frozen fit")
    for i, row in enumerate(states):
        actual = {(d["method"], int(d["target"])): d["arm_name"] for d in replay[state_key(row)]}
        for method in bs.METHODS:
            for target in bs.TARGETS:
                if actual[(method, target)] != fit["candidate_names"][choices[f"{method}@{target}"][i]]:
                    raise ValueError("Frozen CPU selector differs from prefix-time dynamic decision")
    oracle_table = bs.OracleBudgetTable(errors, costs, len(states) * int(costs.max()))
    oracles, baselines = {}, {}
    for target in bs.TARGETS:
        frozen = fit["baselines"][str(target)]
        static_index = frozen["best_static"]["index"]
        static_choices = np.full(len(states), static_index, dtype=int)
        probabilities = np.asarray(frozen["state_blind_mixture"]["probabilities"])
        expected = errors @ probabilities
        eligible = np.flatnonzero(costs <= target)
        hindsight_static = min(eligible, key=lambda i: (errors[:, i].mean(), costs[i], i))
        baselines[str(target)] = dict(
            validation_frozen_best_static=summarize(errors, static_choices, costs, states, target),
            validation_frozen_state_blind_mixture=dict(probabilities=probabilities.tolist(),
                expected_mean_rmse=float(expected.mean()), expected_mean_calls=float(probabilities @ costs),
                task_episode_macro_expected_rmse=task_episode_mean(expected, states),
                scope="Frozen validation-fitted randomized policy; values are expectations, not an observed rollout or guaranteed per-batch realized cost."),
            test_hindsight_best_static_diagnostic=dict(name=fit["candidate_names"][hindsight_static],
                **summarize(errors, np.full(len(states), hindsight_static), costs, states, target)),
            test_hindsight_optimal_state_blind_diagnostic=bs.optimal_state_blind(errors, costs, target))
        oracles[str(target)] = summarize(errors, oracle_table.choose(target * len(states)), costs, states, target)
        for method in bs.METHODS:
            key = f"{method}@{target}"
            ix = choices[key]
            values = errors[np.arange(len(states)), ix]
            summaries[key]["vs_validation_frozen_static"] = paired_bootstrap(values - errors[:, static_index], states)
            summaries[key]["vs_validation_frozen_state_blind_expected"] = paired_bootstrap(values - expected, states)
            summaries[key]["oracle_at_actual_cost"] = summarize(errors, oracle_table.choose(int(costs[ix].sum())), costs, states)
    nested = {}
    for target in bs.TARGETS:
        for candidate, reference in (("prefix_control", "input_only"), ("plus_world", "prefix_control")):
            difference = errors[np.arange(len(states)), choices[f"{candidate}@{target}"]] - errors[np.arange(len(states)), choices[f"{reference}@{target}"]]
            nested[f"{candidate}-{reference}@{target}"] = dict(
                paired_difference=paired_bootstrap(difference, states),
                mean_calls_difference=summaries[f"{candidate}@{target}"]["mean_calls"] - summaries[f"{reference}@{target}"]["mean_calls"],
                same_actual_total_calls=summaries[f"{candidate}@{target}"]["total_calls"] == summaries[f"{reference}@{target}"]["total_calls"],
                scope="Same nominal budget, frozen validation penalties; report actual cost differences, not a guaranteed equal-cost ablation.")
    all_static = {name: summarize(data["rmse8"], np.full(len(states), i), data["calls"][0], states)
                  for i, name in enumerate(names)}
    result = dict(schema_version=1, complete=True, test_accessed_only_for_evaluation=True, sr_measured=False,
                  deployment_latency_measured=False, candidate_names=fit["candidate_names"], candidate_costs=costs.tolist(),
                  states=len(states), tasks=len({task(r) for r in states}), episodes=len({(task(r), episode(r)) for r in states}),
                  selected_representatives=fit["representative_selection"], methods=summaries, rmse32=metrics32,
                  baselines=baselines, oracle_upper_bound_on_available_improvement=oracles,
                  nested_feature_comparisons=nested, all_static_arms_diagnostic=all_static,
                  dynamic_replay_verified=True, test_dataset_sha256=dataset_identity(dataset),
                  fit_sha256=sha(Path(fit_dir) / "FIT.json"), fit_receipt_sha256=sha(Path(fit_dir) / "FIT_COMPLETE.json"),
                  source_hashes={str(Path(__file__).resolve()): sha(__file__), str(Path(bs.__file__).resolve()): sha(bs.__file__)},
                  limitations=[
                      "No success-rate or deployment-latency claim; budget counts actual action-layer calls only.",
                      "Frozen validation penalties can exceed or under-use the nominal test budget; no test retuning is performed.",
                      "Test hindsight static/mixture and oracle inspect labels only as diagnostic bounds, never as deployed selectors.",
                      "Oracle minimizes RMSE within the frozen three-candidate bank, not true control error or SR.",
                      "Few held-out tasks, multiple exploratory comparisons, and within-episode correlation limit uncertainty estimates.",
                      "Observed P90/P95/max are descriptive; no stable-tail claim.",
                      "The motion heuristic uses normalized step0 coarse joint predictions, not RealtimeWAM physical displacement."
                  ])
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "RESULTS.json", result)
    with (output / "per_state.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["state_id", "task", "episode", "method", "target", "arm", "calls", "rmse8", "rmse32"])
        for key, ix in choices.items():
            method, target = key.split("@")
            for i, row in enumerate(states):
                writer.writerow([state_key(row), task(row), episode(row), method, target, fit["candidate_names"][ix[i]],
                                 costs[ix[i]], errors[i, ix[i]], errors32[i, ix[i]]])
    write_report(result, output / "REPORT_ZH.md")
    dump(output / "COMPLETE.json", dict(complete=True, files={name: sha(output / name) for name in ("RESULTS.json", "REPORT_ZH.md", "per_state.csv")},
                                         fit_sha256=result["fit_sha256"], test_dataset_sha256=result["test_dataset_sha256"]))
    print("EVALUATION_COMPLETE", str(output), flush=True)
    return result


def write_report(result, path):
    lines = ["# 动态预算：决策前特征与计算收益筛查", "",
             f"完整测试：{result['states']} 状态、{result['tasks']} 个未见任务、{result['episodes']} 个 episode。",
             "这里的“未见任务”仅指调度校准与选择器开发未见，不代表基础模型预训练未见。",
             "训练、validation 冻结与 test 评估分阶段执行。候选代表、标准化、模型、阈值及预算惩罚在 test 采集前固定。真实前缀决策续跑已与对应独立候选逐位核对。", "",
             "这是离线动作误差和实际 action 层调用评估，没有闭环 SR 或部署速度结果。Full 和 166 调用恢复分支只作静态诊断，不进入动态候选库。", "",
             "## 冻结候选", "", "| 调用数 | validation 选择的代表 |", "|---:|---|"]
    lines += [f"| {cost} | {selection['selected']} |" for cost, selection in result["selected_representatives"].items()]
    lines += ["", "## 前8动作误差与真实成本", "",
              "负成本漂移表示未用满预算，正值表示超出名义目标；超预算结果不能称为在该目标预算下的改进。", "",
              "| 方法 | 目标 | 实际均值调用 | 成本漂移 | RMSE均值 | P95（描述） | 相对全局直方图随机期望 | 相对任务内随机期望 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, row in result["methods"].items():
        random = row["same_histogram_random"]
        lines.append(f"| {key} | {row['target']} | {row['mean_calls']:.3f} | {row['actual_cost_drift']:+.3f} | {row['mean_rmse']:.7f} | {row['p95_rmse']:.7f} | {random['global']['selected_minus_expected_mean']:+.7f} | {random['within_task']['selected_minus_expected_mean']:+.7f} |")
    lines += ["", "随机对照保持每个已冻结策略在 test 上的完整候选直方图与总调用量；任务内随机还保持各任务的直方图。差值为策略减随机期望，负值表示改善。随机分配区间及任务/episode配对区间见 RESULTS.json。", "",
              "## 静态、无状态混合与 oracle", "",
              "| 目标 | validation冻结静态 RMSE | validation冻结混合期望 RMSE | 混合期望调用 | test事后最佳静态 RMSE | test事后最佳无状态混合 RMSE | oracle RMSE下界 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for target, row in result["baselines"].items():
        mixture = row["validation_frozen_state_blind_mixture"]
        lines.append(f"| {target} | {row['validation_frozen_best_static']['mean_rmse']:.7f} | {mixture['expected_mean_rmse']:.7f} | {mixture['expected_mean_calls']:.3f} | {row['test_hindsight_best_static_diagnostic']['mean_rmse']:.7f} | {row['test_hindsight_optimal_state_blind_diagnostic']['fit_mean_rmse']:.7f} | {result['oracle_upper_bound_on_available_improvement'][target]['mean_rmse']:.7f} |")
    lines += ["", "事后静态、事后混合和 oracle 使用 test 标签，只表示不可部署的诊断上界；不会用于重选候选或重新调节预算。验证冻结混合报告的是随机策略期望，不冒充实际闭环执行。每个动态策略另保存与其真实总成本匹配的 oracle。", "",
              "## 特征增量", "", "| 比较 | 任务/episode均值RMSE差 | 探索95%区间 | 实际均值调用差 |", "|---|---:|---|---:|"]
    for name, row in result["nested_feature_comparisons"].items():
        paired = row["paired_difference"]
        low, high = paired["exploratory_interval95"]
        lines.append(f"| {name} | {paired['task_episode_macro_delta']:+.7f} | [{low:+.7f}, {high:+.7f}] | {row['mean_calls_difference']:+.3f} |")
    lines += ["", "这三个小模型分别使用输入、输入+公共前缀、输入+公共前缀+世界特征，不含任务ID。上表按名义预算配对；若实际成本不同，不能称同成本增量。", "",
              "## 全部静态分支诊断", "", "| 分支 | 实际调用 | 前8平均RMSE | 中位RMSE | P95（描述） |", "|---|---:|---:|---:|---:|"]
    for name, row in result["all_static_arms_diagnostic"].items():
        lines.append(f"| {name} | {row['mean_calls']:.0f} | {row['mean_rmse']:.7f} | {row['median_rmse']:.7f} | {row['p95_rmse']:.7f} |")
    lines += ["", "此表用于报告完整静态候选结果；不根据 test 重新选择138/165调用代表。", "",
              "## 解释边界", "",
              "历史观测与先前探索只用于 development；不能把旧训练/validation 数据重新称为盲测。只有本轮预先保留的新任务 test 承担泛化筛查。",
              "少量未见任务只支持探索性筛查。Bootstrap先抽任务、再抽episode，同episode内状态一起保留；未做多重比较校正，不据此宣称正式显著性或稳定尾部。",
              "简单运动门控使用 step0 粗预测的归一化关节变化，不能视为 RealtimeWAM 的物理末端位移门控复现。所有数值见 RESULTS.json 与 per_state.csv。", ""]
    Path(path).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    aggregation = commands.add_parser("aggregate")
    aggregation.add_argument("--root", type=Path, default=ROOT)
    aggregation.add_argument("--splits", nargs="+", required=True)
    aggregation.add_argument("--output", type=Path, required=True)
    for name in ("fit", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--fit", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "aggregate":
        aggregate(args.root, args.splits, args.output)
    elif args.command == "fit":
        fit_development(args.dataset, args.output)
    else:
        evaluate_test(args.dataset, args.fit, args.output)


if __name__ == "__main__":
    main()
