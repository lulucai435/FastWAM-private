"""Freeze and run a strict-budget CPU mechanism recheck on exposed data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np

import strict_governor as sg

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "dynamic_budget_value_20261103_v1"
METHODS = ("input_only", "prefix_control", "plus_world", "motion_gate", "frozen_static", "frozen_state_blind")
TARGETS = (138, 150)
ORDER_SEED = 20261104
RANDOM_SEED = 20261105
RANDOM_WANTED = 1000
RANDOM_ATTEMPTS = 50000


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def frozen_module(previous=PREVIOUS):
    path = Path(previous) / "budget_selectors.py"
    spec = importlib.util.spec_from_file_location("previous_dynamic_budget_frozen", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def state_id(row):
    return str(row["state_id"]) if "state_id" in row else f"{row['split']}:{row['id']}"


def freeze_protocol(root=ROOT, previous=PREVIOUS):
    root, previous = Path(root), Path(previous)
    if (root / "PROTOCOL.json").exists():
        raise ValueError("Refusing to overwrite the frozen protocol")
    module = frozen_module(previous)
    fit = module.load_frozen_fit(previous / "fit")
    assert fit["candidate_costs"] == [124, 138, 165]
    assert Path(fit["development_dataset_path"]).resolve() == (previous / "development_dataset").resolve()
    assert fit["candidate_source_sha256"] == sha(previous / "SCHEDULES.json")
    assert fit["runtime_features_sha256"] == sha(previous / "runtime_features.py")
    old_complete = read(previous / "results/COMPLETE.json")
    assert old_complete["complete"] and old_complete["fit_sha256"] == sha(previous / "fit/FIT.json")
    for filename, expected in old_complete["files"].items():
        assert sha(previous / "results" / filename) == expected
    sources = [previous / "fit/FIT.json", previous / "fit/FIT_COMPLETE.json", previous / "budget_selectors.py",
               previous / "SCHEDULES.json", previous / "runtime_features.py", previous / "results/COMPLETE.json"]
    datasets = {}
    for label, directory in (("development", "development_dataset"), ("exposed_test", "test_dataset")):
        folder = previous / directory
        meta = read(folder / "DATASET.json")
        assert meta["arrays_sha256"] == sha(folder / "DATASET.npz")
        feature_identity = hashlib.sha256(json.dumps(meta["feature_contract"], sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        assert feature_identity == fit["feature_contract_sha256"]
        assert meta["candidate_source_sha256"] == fit["candidate_source_sha256"]
        assert meta["runtime_features_sha256"] == fit["runtime_features_sha256"]
        identities = fit["development_dataset_sha256"] if label == "development" else old_complete["test_dataset_sha256"]
        for filename, expected in identities.items():
            assert sha(folder / filename) == expected
        sources += [folder / "DATASET.json", folder / "DATASET.npz"]
        orders = sg.fixed_orders(meta["states"], ORDER_SEED)
        datasets[label] = dict(path=str(folder), rows=len(meta["states"]),
            tasks=len({sg.task_name(row) for row in meta["states"]}),
            orders={name: dict(indices=order, state_ids=[state_id(meta["states"][i]) for i in order])
                    for name, order in orders.items()})
    protocol = dict(schema_version=1, date="2026-11-04", experiment="dynamic_budget_strict_20261104_v1",
        purpose="Previously exposed-data mechanism recheck; not a new blind test, predictor training or SR experiment.",
        test_status="All24 test outcomes were already inspected in the previous experiment before this protocol was proposed.",
        development_scope="Reuse144 development rows only for diagnostics; no new model, threshold, penalty, representative, order or seed is chosen from their outcomes.",
        frozen_fit=str(previous / "fit"), fit_sha256=sha(previous / "fit/FIT.json"),
        candidate_names=fit["candidate_names"], candidate_costs=fit["candidate_costs"],
        methods=list(METHODS), targets=list(TARGETS), primary="plus_world at138 in source_order;150 and the fixed interleaved order are prespecified sensitivity checks, never a winner-selection pool.",
        ledger=dict(initial_credit=0, reset="Once per dataset/order/method/target, never at task or episode boundaries.",
            constraint="sum(calls[0:t]) <= target*t for every completed request t>=1",
            current_allowance="target*(completed+1)-spent", min_calls=124, max_calls=165,
            common_prefix_calls=33, prefix_included_in_every_candidate_cost=True,
            no_borrowing=True, no_future_features_or_labels=True, unused_credit_carries_forward=True),
        policies=dict(ridge="Use old gain-lambda*calls utilities, same frozen lambda. Choose maximum utility among currently affordable arms; cheaper arm breaks ties.",
            motion="Keep old frozen preferred tier; if unaffordable choose the highest affordable lower tier.",
            static="Old validation-selected feasible single arm, unchanged.",
            state_blind="Old validation-fitted mixture probabilities; seeded Gumbel priorities and the same feasibility projection. Zero-probability arms receive a fixed negligible score and serve only as a defensive fallback."),
        ordering=dict(source="Exactly the previous aggregated metadata order.",
            interleaved="Shuffle task order and within-task row order with fixed seed, then round-robin tasks. Only metadata determines this diagnostic order; task ID is never a selector feature.", seed=ORDER_SEED),
        random_controls=dict(seed=RANDOM_SEED, requested_accepted=RANDOM_WANTED, max_attempts=RANDOM_ATTEMPTS,
            groups=["global", "within_task"], rejection="Uniform same-histogram permutations accepted only if every cumulative prefix meets the target. Report actual acceptance counts and shortfalls.",
            causal_policy=False, caveat="Both unconstrained and prefix-feasible permutations use the full observed histogram. Prefix feasibility does not make them online policies."),
        oracles=dict(prefix_constrained="Exact DP uses all error labels and enforces every prefix budget; explicitly offline.",
            mean_budget_only="Exact DP with only final total cost; also offline, used to expose the price of the no-borrowing constraint."),
        uncertainty="Permutation intervals measure allocation randomness conditional on the recorded sequence; no confirmatory generalization, bootstrap significance, stable-tail or SR claim.",
        evaluation_timing="Generate all policy decisions for a dataset using only features and fixed costs before accessing its rmse8/rmse32 arrays.",
        datasets=datasets, source_sha256={str(path): sha(path) for path in sources},
        implementation_sha256={str(root / name): sha(root / name) for name in ("strict_governor.py", "evaluate.py", "test_strict_governor.py")},
        gpu_used=False, new_predictor_trained=False, previous_artifacts_modified=False)
    dump(root / "PROTOCOL.json", protocol)
    print("PROTOCOL_FROZEN", sha(root / "PROTOCOL.json"), flush=True)
    return protocol


def verify_protocol(root):
    protocol = read(Path(root) / "PROTOCOL.json")
    for group in ("source_sha256", "implementation_sha256"):
        for filename, expected in protocol[group].items():
            if sha(filename) != expected:
                raise ValueError(f"Frozen identity changed: {filename}")
    return protocol


def utilities_for(module, fit, features, method, target, n, sequence_seed):
    costs = np.asarray(fit["candidate_costs"])
    if method == "frozen_static":
        index = fit["baselines"][str(target)]["best_static"]["index"]
        scores = np.full((n, len(costs)), -1e20)
        scores[:, index] = 0.
        return scores
    if method == "frozen_state_blind":
        probabilities = np.asarray(fit["baselines"][str(target)]["state_blind_mixture"]["probabilities"])
        logp = np.full(len(costs), -1e20)
        logp[probabilities > 0] = np.log(probabilities[probabilities > 0])
        return logp[None, :] + np.random.default_rng(sequence_seed).gumbel(size=(n, len(costs)))
    scores = []
    for i in range(n):
        current = {key: features[key][i] for key in ("input", "prefix", "world", "motion")}
        if method == "motion_gate":
            preferred = fit["candidate_names"].index(module.predict_one(fit, current, method, target))
            scores.append(-np.abs(np.arange(len(costs)) - preferred).astype(float))
        else:
            groups = {key: np.asarray(current[key], dtype=float)[None, :] for key in module.FEATURE_GROUPS[method]}
            gain = module.ridge_predict(fit["models"][method], module.feature_matrix(groups, method))[0]
            scores.append(gain - fit["policy_configs"][method][str(target)]["penalty"] * costs)
    return np.asarray(scores)


def summary(errors, choices, costs, rows):
    values = errors[np.arange(len(errors)), choices]
    return dict(mean_rmse=float(values.mean()), median_rmse=float(np.median(values)),
        p95_rmse_descriptive=float(np.quantile(values, .95)), max_rmse=float(values.max()),
        mean_calls=float(costs[choices].mean()), total_calls=int(costs[choices].sum()),
        histogram=np.bincount(choices, minlength=len(costs)).tolist(),
        per_task={name: float(values[[sg.task_name(row) == name for row in rows]].mean())
                  for name in sorted({sg.task_name(row) for row in rows})})


def evaluate_dataset(label, specification, fit, module, protocol):
    folder = Path(specification["path"])
    meta = read(folder / "DATASET.json")
    names, costs = fit["candidate_names"], np.asarray(fit["candidate_costs"], int)
    selected = [meta["candidate_names"].index(name) for name in names]
    pending = {}
    with np.load(folder / "DATASET.npz", allow_pickle=False) as arrays:
        features = {key: arrays[key].copy() for key in ("input", "prefix", "world", "motion")}
        if not np.all(arrays["calls"][:, selected] == costs):
            raise ValueError("Saved actual costs differ from the frozen bank")
        for order_name, order_spec in specification["orders"].items():
            order = np.asarray(order_spec["indices"], int)
            ordered_features = {key: value[order] for key, value in features.items()}
            rows = [meta["states"][i] for i in order]
            assert [state_id(row) for row in rows] == order_spec["state_ids"]
            for target in protocol["targets"]:
                for method in protocol["methods"]:
                    # State-blind priorities at sequence positions are identical
                    # for both orders. All priorities depend on fixed RNG only.
                    seed = sg.stable_seed(RANDOM_SEED, label, method, target)
                    utilities = utilities_for(module, fit, ordered_features, method, target, len(rows), seed)
                    choices, trace = sg.replay(utilities, costs, target)
                    key = f"{order_name}/{method}@{target}"
                    pending[key] = dict(order=order, rows=rows, target=target, method=method,
                                        order_name=order_name, choices=choices, trace=trace)
        # The complete causal decision table is now fixed. Error arrays are
        # deliberately first accessed here; no label can alter a prior choice.
        errors, errors32 = arrays["rmse8"][:, selected].copy(), arrays["rmse32"][:, selected].copy()
    if not np.isfinite(errors).all() or not np.isfinite(errors32).all():
        raise ValueError("Non-finite archived labels")
    outcomes, decisions, oracles = {}, [], {}
    for key, record in pending.items():
        order, rows, target, method = record["order"], record["rows"], record["target"], record["method"]
        local_errors, local_errors32 = errors[order], errors32[order]
        choices, trace = record["choices"], record["trace"]
        preferred = np.asarray([row["preferred_index"] for row in trace])
        row = summary(local_errors, choices, costs, rows)
        cumulative = np.cumsum(costs[choices])
        assert sg.prefix_feasible(choices, costs, target)
        row.update(target=target, unused_total_calls=int(target * len(rows) - costs[choices].sum()),
            unused_mean_calls=float(target - costs[choices].mean()),
            budget_violations=int(np.sum(cumulative > target * np.arange(1, len(rows) + 1))),
            every_prefix_budget_verified=True, initial_credit=0,
            forced_downgrade_count=sum(value["forced_downgrade"] for value in trace),
            forced_downgrade_fraction=float(np.mean([value["forced_downgrade"] for value in trace])),
            calls_removed_by_governor=sum(value["downgraded_calls"] for value in trace),
            unconstrained_proposals=summary(local_errors, preferred, costs, rows),
            rmse32=summary(local_errors32, choices, costs, rows))
        static_index = fit["baselines"][str(target)]["best_static"]["index"]
        static_values = local_errors[:, static_index]
        selected_values = local_errors[np.arange(len(rows)), choices]
        row["mean_delta_vs_frozen_static"] = float(np.mean(selected_values - static_values))
        row["tasks_improved_vs_frozen_static"] = int(sum(
            np.mean((selected_values - static_values)[[sg.task_name(r) == name for r in rows]]) < 0
            for name in sorted({sg.task_name(r) for r in rows})))
        row["same_histogram_random"] = {}
        # Full random controls are material to the four proposed selectors;
        # fixed baselines get the same audit to expose degenerate histograms.
        for within_task in (False, True):
            kind = "within_task" if within_task else "global"
            row["same_histogram_random"][kind] = sg.random_histogram(
                local_errors, choices, costs, target, [sg.task_name(r) for r in rows],
                within_task=within_task, seed=sg.stable_seed(RANDOM_SEED, label, key, kind),
                wanted=protocol["random_controls"]["requested_accepted"],
                max_attempts=protocol["random_controls"]["max_attempts"])
        outcomes[key] = row
        for i, item in enumerate(trace):
            decisions.append(dict(dataset=label, order=record["order_name"], method=method, target=target,
                state_id=state_id(rows[i]), task=sg.task_name(rows[i]), episode=str(rows[i].get("episode_index")),
                preferred_arm=names[item["preferred_index"]], chosen_arm=names[item["chosen_index"]],
                rmse8=float(selected_values[i]), rmse32=float(local_errors32[i, choices[i]]), **item))
        oracle_key = f"{record['order_name']}@{target}"
        if oracle_key not in oracles:
            oracles[oracle_key] = {}
            for prefix in (True, False):
                oracle = sg.offline_oracle(local_errors, costs, target, require_prefix=prefix)
                oracles[oracle_key]["all_prefixes" if prefix else "final_budget_only"] = dict(
                    summary(local_errors, oracle, costs, rows), causal_policy=False,
                    scope="Offline full-label DP, not an online budget selector.")
    static_rows = {name: summary(errors, np.full(len(errors), i), costs, meta["states"]) for i, name in enumerate(names)}
    comparisons = {}
    for order_name in specification["orders"]:
        for target in protocol["targets"]:
            for comparator in ("prefix_control", "motion_gate", "frozen_state_blind", "frozen_static"):
                world = outcomes[f"{order_name}/plus_world@{target}"]
                reference = outcomes[f"{order_name}/{comparator}@{target}"]
                comparisons[f"{order_name}/world-minus-{comparator}@{target}"] = dict(
                    mean_rmse_delta=world["mean_rmse"] - reference["mean_rmse"],
                    mean_calls_delta=world["mean_calls"] - reference["mean_calls"],
                    same_actual_calls=world["total_calls"] == reference["total_calls"],
                    scope="Both obey the same prefix budget; actual spending may differ. No equal-cost benefit claim when spending differs.")
    return dict(rows=len(meta["states"]), tasks=specification["tasks"], methods=outcomes,
                static_candidates=static_rows, offline_oracles=oracles, world_comparisons=comparisons,
                every_prefix_verified=True, no_labels_used_for_decisions=True), decisions


def run(root=ROOT):
    root = Path(root)
    if (root / "COMPLETE.json").exists():
        raise ValueError("Refusing to overwrite completed diagnostics")
    protocol = verify_protocol(root)
    module = frozen_module(Path(protocol["frozen_fit"]).parent)
    fit = module.load_frozen_fit(protocol["frozen_fit"])
    results, decisions = {}, []
    for label in ("development", "exposed_test"):
        result, records = evaluate_dataset(label, protocol["datasets"][label], fit, module, protocol)
        results[label] = result
        decisions += records
        print("CPU_DIAGNOSTIC_COMPLETE", label, result["rows"], flush=True)
    verify_protocol(root)
    output = dict(schema_version=1, complete=True, protocol_sha256=sha(root / "PROTOCOL.json"),
        fit_sha256=protocol["fit_sha256"], datasets=results, gpu_used=False, sr_measured=False,
        deployment_latency_measured=False, new_predictor_trained=False,
        evaluation_scope="Post-exposure mechanism recheck; sequence-level offline replay of causal frozen decisions, not new closed-loop/GPU execution.")
    dump(root / "RESULTS.json", output)
    with (root / "per_decision.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    write_report(output, protocol, root / "REPORT_ZH.md")
    dump(root / "COMPLETE.json", dict(complete=True, protocol_sha256=output["protocol_sha256"],
        files={name: sha(root / name) for name in ("RESULTS.json", "REPORT_ZH.md", "per_decision.csv")},
        previous_artifacts_modified=False))
    print("STRICT_BUDGET_COMPLETE", sha(root / "RESULTS.json"), flush=True)
    return output


def write_report(result, protocol, path):
    test = result["datasets"]["exposed_test"]
    lines = ["# 严格累计预算：已曝光状态的机制复验", "",
        "本轮使用上轮冻结 FIT 与已采集的144个 development、24个已曝光 test 状态。不训练预测器、不改候选代表/阈值/lambda、不运行GPU或闭环，不把旧测试重新称为盲测。", "",
        "每个顺序独立从零信用开始，全局账本不按任务或episode重置；每完成t次请求，实际action层调用累计不超过目标预算×t。每个候选成本已包含33次公共前缀调用。未用完的额度可延后使用，不允许初始透支。", "",
        "ridge保留原 gain−lambda×calls，在当前可承担候选中选择最大效用；运动门控仅在必要时降档。所有决策完成后才读取动作误差数组。", "",
        "## 严格预算与动作误差", "",
        "原顺序为主诊断，固定seed交错是事先指定的顺序敏感性检查，两者均完整报告，不根据结果择优。", "",
        "| 顺序 | 方法 | 目标 | 实际均值调用 | 欠用 | 强制降档 | 前8平均RMSE | 全局可行随机差 | 任务内可行随机差 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, row in test["methods"].items():
        order, method = key.split("/")
        random = row["same_histogram_random"]
        def format_delta(kind):
            value = random[kind]["observed_minus_prefix_feasible_expected"]
            return "无接受样本" if value is None else f"{value:+.7f}"
        lines.append(f"| {order} | {method} | {row['target']} | {row['mean_calls']:.3f} | {row['unused_mean_calls']:.3f} | {row['forced_downgrade_count']}/{test['rows']} | {row['mean_rmse']:.7f} | {format_delta('global')} | {format_delta('within_task')} |")
    lines += ["", "所有已报告策略均逐前缀验证预算。表中随机差为策略RMSE减随机期望，负值表示更低。相同目标不保证相同实际花费；与前缀/运动/静态/无状态混合的实际成本差保存在RESULTS.json。", "",
        "## 同直方图随机的拒绝采样", "",
        f"每个控制最多尝试{protocol['random_controls']['max_attempts']}次，目标接受{protocol['random_controls']['requested_accepted']}次。随机排列保持完整候选直方图与实际总成本，任务内版本还保持各任务直方图；只接受每个前缀均可承担的排列。", "",
        "这些是事后离线对照：它们知道整条序列的候选直方图，不能因预算可行就称为在线因果策略。分配区间仅描述固定序列上的随机分配变化，不是任务泛化置信区间。", "",
        "| 策略 | 对照 | 接受/尝试 | 是否达到目标 | 不同接受排列数 | 随机分配均值95%区间 |",
        "|---|---|---:|---|---:|---|"]
    for key, row in test["methods"].items():
        for kind, random in row["same_histogram_random"].items():
            interval = random["prefix_feasible_assignment_interval95"]
            formatted = "无" if interval is None else f"[{interval[0]:.7f}, {interval[1]:.7f}]"
            lines.append(f"| {key} | {kind} | {random['accepted']}/{random['attempts']} | {random['reached_requested_count']} | {random['unique_accepted_assignments']} | {formatted} |")
    lines += ["", "## oracle空间", "",
        "| 顺序/目标 | 每前缀可行oracle RMSE | 仅总预算oracle RMSE | 前缀oracle实际均值调用 |",
        "|---|---:|---:|---:|"]
    for key, row in test["offline_oracles"].items():
        lines.append(f"| {key} | {row['all_prefixes']['mean_rmse']:.7f} | {row['final_budget_only']['mean_rmse']:.7f} | {row['all_prefixes']['mean_calls']:.3f} |")
    lines += ["", "两个oracle都使用全体误差标签，是不可部署的事后DP。每前缀oracle也不是在线算法，只给此序列、候选库和预算约束下的误差下界。", "",
        "## 解释范围", "",
        "严格预算只约束层调用次数，未测量GPU实际时延、特征提取开销或SR。这是预存独立状态动作上的策略重放；没有新执行整条闭环轨迹。两个顺序的账本是诊断假设，不构成实际机器人请求分布。", "",
        "24状态仅来自6个已曝光任务。任务ID只用于预先确定交错顺序和随机分组，不输入选择器。不得根据本轮结果调整模型、seed或规则再继续把这些状态当作确认性测试。", "",
        "完整development诊断、所有前缀账本、原始不受约束提议及强制降档记录见RESULTS.json和per_decision.csv。", ""]
    Path(path).write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    arguments = parser.parse_args()
    freeze_protocol() if arguments.prepare else run()
