"""CPU-only, post-hoc headroom diagnostics for a completed frozen frontier scan.

This file is intentionally separate from the sealed acquisition protocol. It
never changes masks or fits a deployable policy. Oracle choices use observed
per-state action errors: finite-library hindsight, not SR or dynamic-policy gains.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CAPS = (97, 111, 124, 138, 150, 165)
WEIGHTED_BANK = ("full", "g50_qfixed_weighted_b165", "qfixed_weighted_b138",
                 "qfixed_weighted_b124", "qfixed_weighted_b111", "qfixed_weighted_b97")
ERROR_KEYS = ("rmse8", "rmse32", "max_abs8", "max_abs32")
TIMING_KEYS = ("model_wall", "action_wall", "action_event")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 1 and values.size and np.isfinite(values).all()
    return dict(count=int(values.size), mean=float(values.mean()), median=float(np.median(values)),
                p90=float(np.percentile(values, 90)), p95=float(np.percentile(values, 95)),
                minimum=float(values.min()), maximum=float(values.max()))


def exact_oracle(errors, calls, caps):
    """Multiple-choice knapsack DP, exactly one measured arm per state.

    Costs are exact integer fresh-layer calls. Objectives use unrounded float64
    RMSE sums. Ties at an exact cost retain the first arm in the supplied order;
    final equal objectives prefer the lower cost. No error quantization or
    continuous-budget relaxation is used.
    """
    errors = np.asarray(errors, dtype=np.float64)
    calls = np.asarray(calls)
    assert errors.ndim == 2 and errors.shape[1] == len(calls)
    assert errors.shape[0] and np.isfinite(errors).all() and (errors >= 0).all()
    assert np.equal(calls, calls.astype(int)).all() and (calls > 0).all()
    calls = calls.astype(np.int64)
    n, k = errors.shape
    limits = [int(np.floor(float(cap) * n)) for cap in caps]
    assert limits and min(limits) >= n * int(calls.min())
    maximum = max(limits)
    previous = np.full(maximum + 1, np.inf)
    previous[0] = 0.
    back = np.full((n, maximum + 1), -1, dtype=np.int16)
    for state in range(n):
        current = np.full(maximum + 1, np.inf)
        for arm in range(k):
            cost = int(calls[arm])
            if cost > maximum:
                continue
            candidate = previous[:maximum + 1 - cost] + errors[state, arm]
            target = current[cost:]
            improve = candidate < target
            target[improve] = candidate[improve]
            back[state, cost:][improve] = arm
        previous = current
    outputs = []
    for cap, limit in zip(caps, limits):
        total = int(np.argmin(previous[:limit + 1]))
        assert np.isfinite(previous[total])
        remaining, selected = total, np.empty(n, dtype=int)
        for state in range(n - 1, -1, -1):
            selected[state] = int(back[state, remaining])
            assert selected[state] >= 0
            remaining -= int(calls[selected[state]])
        assert remaining == 0 and int(calls[selected].sum()) == total <= limit
        objective = float(errors[np.arange(n), selected].sum())
        assert np.isclose(objective, previous[total], rtol=1e-14, atol=1e-15)
        outputs.append(dict(mean_call_cap=cap, total_call_cap=limit, actual_total_calls=total,
                            actual_mean_calls=total / n, mean_rmse8=objective / n,
                            selected_indices=selected.tolist()))
    return outputs


def self_test():
    errors = np.array([[.8, .2, 0.], [.1, .4, 0.], [.6, .1, 0.], [.4, .3, 0.]])
    calls = np.array([2, 3, 5])
    caps = [2, 2.5, 3, 3.75, 5]
    answers = exact_oracle(errors, calls, caps)
    for result in answers:
        feasible = []
        for choice in itertools.product(range(3), repeat=4):
            total = int(calls[list(choice)].sum())
            if total <= result["total_call_cap"]:
                value = float(errors[np.arange(4), list(choice)].sum())
                feasible.append((value, total))
        value, total = min(feasible)
        assert np.isclose(result["mean_rmse8"] * 4, value, rtol=0, atol=1e-15)
        assert result["actual_total_calls"] == total
    tied = exact_oracle(np.zeros((2, 2)), [2, 3], [3])[0]
    assert tied["actual_total_calls"] == 4 and tied["selected_indices"] == [0, 0]
    return dict(passed=True, exhaustive_assignments=3 ** 4, caps_checked=len(caps),
                lowest_cost_tie_checked=True)


def load_completed(attempt):
    summary_path, complete_path = attempt / "SUMMARY.json", attempt / "COMPLETE.json"
    assert summary_path.exists() and complete_path.exists(), "Final scan SUMMARY/COMPLETE required"
    summary, complete = read(summary_path), read(complete_path)
    assert complete["files"]["SUMMARY.json"] == sha(summary_path)
    assert summary["all_required_gates_passed"] and summary["cross_batch_anchor_actions_exact"]
    assert summary["development_only"] and not summary["sr_measured"]
    pins = {str(path): sha(path) for path in (summary_path, complete_path, Path(__file__).resolve())}
    for filename in ("COHORT.json", "SCHEDULES.json", "PROTOCOL.json"):
        path = ROOT / filename
        assert sha(path) == summary[filename.replace(".json", "").lower() + "_sha256"]
        pins[str(path)] = sha(path)
    states = read(ROOT / "COHORT.json")["states"]
    arms = read(ROOT / "SCHEDULES.json")["arms"]
    assert len(states) == summary["quality_states"] == 24
    assert len(arms) == len(summary["arms"]) == 19
    assert len({state["state_id"] for state in states}) == len(states)
    records, per_arm = {}, {arm["name"]: arm for arm in summary["arms"]}
    batches = sorted({entry["batch"] for arm in summary["arms"] for entry in arm["batches"]})
    for batch in batches:
        folder = attempt / "batches" / f"batch_{batch:03d}"
        assert (folder / "COMPLETE.json").exists()
        for state in states:
            path = folder / "states" / f"state_{state['id']:05d}" / "metrics.json"
            metric = read(path)
            assert metric["state"]["state_id"] == state["state_id"]
            assert metric["compiled_plain_graph_exact"] and metric["compiled_repeat_exact"]
            for row in metric["rows"]:
                key = (batch, state["state_id"], row["arm"])
                assert key not in records
                records[key] = row
            pins[str(path)] = sha(path)
    for name, arm in per_arm.items():
        for entry in arm["batches"]:
            for error in ERROR_KEYS:
                measured = [records[(entry["batch"], s["state_id"], name)]["errors"][error] for s in states]
                np.testing.assert_array_equal(measured, entry["quality"][error]["samples"])
    return summary, states, arms, per_arm, records, pins


def compare_arms(states, arms, per_arm, records):
    raw = {arm["calls"]: arm["name"] for arm in arms if arm["family"] == "raw_acs"}
    rows = []
    for arm in arms:
        name = arm["name"]
        if name == "full":
            continue
        batch = per_arm[name]["batches"][0]["batch"]
        references = list(dict.fromkeys((raw[arm["calls"]], "global50")))
        for reference in references:
            if name == reference:
                continue
            assert all((batch, s["state_id"], reference) in records for s in states), "Use same-batch references"
            candidate = [records[(batch, s["state_id"], name)] for s in states]
            baseline = [records[(batch, s["state_id"], reference)] for s in states]
            quality = {}
            for key in ERROR_KEYS:
                a = np.asarray([row["errors"][key] for row in candidate])
                b = np.asarray([row["errors"][key] for row in baseline])
                quality[key] = dict(candidate=stats(a), reference=stats(b), paired_delta=stats(a - b),
                                    mean_ratio=float(a.mean() / b.mean()) if b.mean() else None,
                                    p95_difference=float(np.percentile(a, 95) - np.percentile(b, 95)),
                                    improved_states=int(np.sum(a < b)), worsened_states=int(np.sum(a > b)),
                                    equal_states=int(np.sum(a == b)))
            timing = {}
            timed = [i for i, row in enumerate(candidate) if "timing" in row]
            assert timed and all("timing" in baseline[i] for i in timed)
            for key in TIMING_KEYS:
                a = np.asarray([candidate[i]["timing"][key]["median"] for i in timed])
                b = np.asarray([baseline[i]["timing"][key]["median"] for i in timed])
                assert (a > 0).all() and (b > 0).all()
                timing[key] = dict(candidate_state_medians_ms=stats(a), reference_state_medians_ms=stats(b),
                                   candidate_over_reference_latency=stats(a / b),
                                   reference_over_candidate_speedup=stats(b / a))
            rows.append(dict(arm=name, calls=arm["calls"], family=arm["family"], reference=reference,
                             batch=batch, quality=quality, timing=timing,
                             timing_state_ids=[states[i]["state_id"] for i in timed]))
    return rows


def oracle_diagnostics(states, arms, per_arm, records):
    by_name = {arm["name"]: arm for arm in arms}
    output = {}
    groups = dict(weighted_one_mask_per_budget=list(WEIGHTED_BANK), all_frozen_masks=[a["name"] for a in arms])
    for group, names in groups.items():
        calls = np.asarray([by_name[name]["calls"] for name in names])
        errors = np.asarray([[records[(per_arm[name]["batches"][0]["batch"], state["state_id"], name)]["errors"]["rmse8"]
                              for name in names] for state in states])
        results = exact_oracle(errors, calls, CAPS)
        for result in results:
            selected = np.asarray(result.pop("selected_indices"))
            histogram = np.bincount(selected, minlength=len(names))
            fractions = histogram / len(states)
            random_expected = float(np.dot(fractions, errors.mean(0)))
            task_expected_sum = 0.
            for task in sorted({s["task_name"] for s in states}):
                indices = [i for i, state in enumerate(states) if state["task_name"] == task]
                counts = np.bincount(selected[indices], minlength=len(names))
                task_expected_sum += float(np.dot(counts, errors[indices].mean(0)))
            feasible = np.flatnonzero(calls <= result["mean_call_cap"])
            best = int(feasible[np.argmin(errors[:, feasible].mean(0))])
            selected_errors = errors[np.arange(len(states)), selected]
            result.update(histogram={name: int(count) for name, count in zip(names, histogram) if count},
                          error_distribution=stats(selected_errors),
                          selections=[dict(state_id=state["state_id"], task=state["task_name"],
                                           arm=names[int(selected[i])], calls=int(calls[selected[i]]),
                                           rmse8=float(selected_errors[i])) for i, state in enumerate(states)],
                          matched_histogram_random_expected_rmse8=random_expected,
                          matched_task_histogram_random_expected_rmse8=task_expected_sum / len(states),
                          oracle_minus_matched_random_rmse8=result["mean_rmse8"] - random_expected,
                          posthoc_best_fixed_under_cap=dict(arm=names[best], calls=int(calls[best]),
                                                           mean_rmse8=float(errors[:, best].mean())),
                          posthoc_best_fixed_at_most_oracle_actual_cost=None)
            affordable = np.flatnonzero(calls * len(states) <= result["actual_total_calls"])
            best_actual = int(affordable[np.argmin(errors[:, affordable].mean(0))])
            result["posthoc_best_fixed_at_most_oracle_actual_cost"] = dict(
                arm=names[best_actual], calls=int(calls[best_actual]), mean_rmse8=float(errors[:, best_actual].mean()))
        assert all(results[i + 1]["mean_rmse8"] <= results[i]["mean_rmse8"] + 1e-15 for i in range(len(results) - 1))
        output[group] = dict(arms=names, caps=results)
    return output


def plot_frontier(out, summary, oracles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    budgets = (97, 111, 124, 138, 165, 300)
    palette = plt.get_cmap("viridis")
    colors = {budget: palette(i / (len(budgets) - 1)) for i, budget in enumerate(budgets)}
    markers = {"raw_acs": "o", "equal_budget_exchange": "X", "fixed_quota_weighted": "^",
               "free_quota_weighted": "v", "terminal_plain": "s", "full_reference": "*"}
    labels = {"raw_acs": "Raw ACS", "equal_budget_exchange": "Exchange", "fixed_quota_weighted": "Weighted fixed",
              "free_quota_weighted": "Weighted free", "terminal_plain": "Terminal anchor", "full_reference": "Full"}
    fig, axes = plt.subplots(2 if oracles else 1, 1, figsize=(10, 10 if oracles else 6), squeeze=False)
    ax = axes[0, 0]
    for arm in summary["arms"]:
        entry = arm["batches"][0]
        x = entry["latency_ratios_to_same_batch_anchors"]["global50"]["model_wall"]["mean"]
        y = entry["quality"]["rmse8"]["mean"]
        ax.scatter(x, y, s=95 if arm["name"] == "full" else 65, marker=markers[arm["family"]],
                   color=colors[arm["calls"]], edgecolor="black", linewidth=.5, zorder=3)
        if arm["name"] in ("full", "global50", "global75", "qfixed_weighted_b97", "terminal_plain_b97"):
            ax.annotate(arm["name"], (x, y), xytext=(5, 6), textcoords="offset points", fontsize=8)
    ax.axvline(1., color="0.6", linewidth=.8, linestyle=":")
    ax.set(xlabel="Full-plan latency / same-batch Global50 latency", ylabel="Mean RMSE8 vs compiled Full300",
           title="Static corrected-budget frontier (24 development states)")
    ax.grid(alpha=.2)
    style_handles = [Line2D([], [], marker=marker, color="0.3", linestyle="", label=labels[family], markersize=7)
                     for family, marker in markers.items()]
    ax.legend(handles=style_handles, fontsize=8, loc="best", ncol=2)
    if oracles:
        ax2 = axes[1, 0]
        for color, (group, content) in zip(("tab:blue", "tab:orange"), oracles.items()):
            rows = content["caps"]
            short = "6 fixed weighted masks" if group == "weighted_one_mask_per_budget" else "All 19 masks"
            ax2.plot([row["actual_mean_calls"] for row in rows], [row["mean_rmse8"] for row in rows],
                     "o-", color=color, label=short + ": offline oracle")
            ax2.plot([row["actual_mean_calls"] for row in rows],
                     [row["matched_histogram_random_expected_rmse8"] for row in rows],
                     "x--", color=color, alpha=.65, label=short + ": matched random expectation")
        ax2.set(xlabel="Actual mean fresh action-layer calls", ylabel="Mean RMSE8",
                title="Finite-library hindsight only; no SR or deployable-policy bound")
        ax2.grid(alpha=.2)
        ax2.legend(fontsize=8, loc="best")
    budget_handles = [Line2D([], [], marker="o", color=colors[budget], linestyle="", label=str(budget), markersize=7)
                      for budget in budgets]
    fig.legend(handles=budget_handles, title="Fresh calls / inference (upper panel)", loc="lower center", ncol=6,
               fontsize=8, title_fontsize=9, bbox_to_anchor=(.5, .005))
    fig.tight_layout(rect=(0, .065 if oracles else .11, 1, 1))
    paths = [out / "frontier.png", out / "frontier.pdf"]
    for path in paths:
        fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return paths


def write_outputs(attempt, summary, states, arms, comparisons, oracles, pins):
    out = attempt / "analysis"
    out.mkdir(exist_ok=True)
    targets = [out / name for name in ("HEADROOM.json", "COMPARISONS.csv", "ORACLE_CURVE.csv", "HEADROOM_ZH.md")]
    assert not any(path.exists() for path in targets + [out / "frontier.png", out / "frontier.pdf"]), "Do not overwrite completed headroom analysis"
    scope = ("事后有限候选库诊断；24个已暴露development状态。Oracle读取真实误差且逐状态知道候选结果，"
             "不是可部署控制器、真实动态预算收益、成功率上限或SR测量。固定策略比较同样是事后诊断。")
    document = dict(schema_version=1, analysis="corrected_static_frontier_headroom", scope=scope,
                    inputs=pins, quality_states=len(states), timing_states=summary["timing_states"],
                    comparisons=comparisons, oracles=oracles, sr_measured=False, dynamic_policy_measured=False,
                    oracle_algorithm="Exact integer-cost multiple-choice DP; float64 RMSE sums, no error quantization",
                    random_scope="Exact expected RMSE under uniformly shuffled oracle arm histogram; same total calls. Task-conditioned version also preserves per-task histograms. No simulation/CI or trained selector.",
                    fixed_scope="Best single arm among the stated library with cost <= cap; cost may be lower than oracle, so not automatically an equal-cost comparison.",
                    timing_scope="Paired state medians from each candidate's own batch; ratio of latency <1 faster, speedup >1 faster.",
                    statistical_scope="Descriptive only; correlated within-episode states, no significance or stable tail claim")
    targets[0].write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    with targets[1].open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "calls", "reference", "batch", "rmse8_mean", "reference_rmse8_mean",
                         "paired_rmse8_delta_mean", "rmse8_p95_delta", "improved_states",
                         "plan_latency_ratio_mean", "plan_speedup_mean", "action_speedup_mean"])
        for row in comparisons:
            q, t = row["quality"]["rmse8"], row["timing"]
            writer.writerow([row["arm"], row["calls"], row["reference"], row["batch"], q["candidate"]["mean"],
                             q["reference"]["mean"], q["paired_delta"]["mean"], q["p95_difference"], q["improved_states"],
                             t["model_wall"]["candidate_over_reference_latency"]["mean"],
                             t["model_wall"]["reference_over_candidate_speedup"]["mean"],
                             t["action_wall"]["reference_over_candidate_speedup"]["mean"]])
    with targets[2].open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["library", "mean_call_cap", "actual_mean_calls", "oracle_rmse8", "matched_random_rmse8",
                         "task_matched_random_rmse8", "best_fixed_under_cap", "best_fixed_calls", "best_fixed_rmse8"])
        for group, content in oracles.items():
            for row in content["caps"]:
                fixed = row["posthoc_best_fixed_under_cap"]
                writer.writerow([group, row["mean_call_cap"], row["actual_mean_calls"], row["mean_rmse8"],
                                 row["matched_histogram_random_expected_rmse8"], row["matched_task_histogram_random_expected_rmse8"],
                                 fixed["arm"], fixed["calls"], fixed["mean_rmse8"]])
    lines = ["# 修正预算计算空间：事后诊断", "", scope, "",
             "误差以相同backend的Full300为参考；所有时延比较使用同batch、同状态的多轮中位数。以下速度比为reference/candidate，>1表示更快。", "",
             "| 分支 | 调用 | 对照 | 平均RMSE8差 | P95差 | 改善状态 | 完整plan速度比 | 动作速度比 |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in comparisons:
        q, t = row["quality"]["rmse8"], row["timing"]
        lines.append(f"| {row['arm']} | {row['calls']} | {row['reference']} | {q['paired_delta']['mean']:+.7f} | {q['p95_difference']:+.7f} | {q['improved_states']}/{len(states)} | {t['model_wall']['reference_over_candidate_speedup']['mean']:.4f} | {t['action_wall']['reference_over_candidate_speedup']['mean']:.4f} |")
    if oracles:
        lines += ["", "## 有限库离线oracle", "", "每个状态选一个已测mask，在总调用≤24×cap的整数约束下最小化平均RMSE8。没有拟合特征或控制器。6分支库每个预算仅一个固定weighted mask；19分支库允许逐状态改变预算和同预算mask，收益混合了两种选择空间。", "",
                  "随机列是保持oracle完整mask直方图及总计算量、随机打乱状态分配的精确期望；并非执行过的动态策略。固定列是cap以内事后最佳固定分支，计算量不一定相等。", "",
                  "| 候选库 | 调用cap | 实际均值调用 | oracle RMSE8 | 同直方图随机期望 | 任务内随机期望 | 最佳固定RMSE8 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for group, content in oracles.items():
            for row in content["caps"]:
                lines.append(f"| {group} | {row['mean_call_cap']} | {row['actual_mean_calls']:.3f} | {row['mean_rmse8']:.7f} | {row['matched_histogram_random_expected_rmse8']:.7f} | {row['matched_task_histogram_random_expected_rmse8']:.7f} | {row['posthoc_best_fixed_under_cap']['mean_rmse8']:.7f} |")
        lines += ["", "逐状态选择、实际计算量、直方图和固定对照名称见HEADROOM.json。Oracle没有计入可部署信号提取/决策开销，也没有把层调用量转换为混合策略真实时延。"]
    lines += ["", "这些数据只描述已测候选和已有24状态，不能用于宣称SR上限、盲测泛化或选定新mask；尾部和状态计数是描述统计。"]
    targets[3].write_text("\n".join(lines) + "\n")
    targets.extend(plot_frontier(out, summary, oracles))
    receipt = dict(inputs=pins, files={path.name: sha(path) for path in targets}, posthoc=True)
    (out / "HEADROOM_COMPLETE.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print("HEADROOM_COMPLETE", out, "comparisons", len(comparisons), "oracle_libraries", len(oracles), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", help="Completed attempt name under this experiment's attempts/")
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="CPU DP vs exhaustive toy fixture only")
    options = parser.parse_args()
    if options.self_test:
        assert options.attempt is None, "Self-test does not read experiment outputs"
        print(json.dumps(self_test(), sort_keys=True))
        return
    assert options.attempt and Path(options.attempt).name == options.attempt
    attempt = ROOT / "attempts" / options.attempt
    summary, states, arms, per_arm, records, pins = load_completed(attempt)
    comparisons = compare_arms(states, arms, per_arm, records)
    oracles = {} if options.skip_oracle else oracle_diagnostics(states, arms, per_arm, records)
    write_outputs(attempt, summary, states, arms, comparisons, oracles, pins)


if __name__ == "__main__":
    main()
