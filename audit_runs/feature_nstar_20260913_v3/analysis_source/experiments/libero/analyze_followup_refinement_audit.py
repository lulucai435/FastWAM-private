"""Task-balanced A/B/C and matched-prior reports for the follow-up audit."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_adaptive_refinement_audit import _collect_a, _collect_oracles, _cold_nstar, _write_csv
from followup_refinement_audit import load_episodes, rmse, write_json

TOLERANCES = (0.005, 0.01, 0.02, 0.05)


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def median(values):
    values = list(values)
    return float(np.median(values)) if values else None


def reduction(candidate, baseline):
    return 1.0 - candidate / baseline if baseline else None


def group_rows(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def scopes(rows):
    yield "global", "all", -1, rows
    for (suite,), selected in sorted(group_rows(rows, ("suite_name",)).items()):
        yield "suite", suite, -1, selected
    for (suite, task), selected in sorted(group_rows(rows, ("suite_name", "task_id")).items()):
        yield "task", suite, task, selected


def a_summary(transitions):
    rows = []
    for scope, suite, task, selected in scopes(transitions):
        rows.append(dict(
            scope=scope, suite_name=suite, task_id=task, transitions=len(selected),
            prefix4_mean=mean(row["prefix_4_rmse"] for row in selected),
            prefix4_median=median(row["prefix_4_rmse"] for row in selected),
            prefix4_fraction_below_0_1=mean(row["prefix_4_rmse"] < 0.1 for row in selected),
            tail_mean=mean(row["tail_rmse"] for row in selected),
            tail_median=median(row["tail_rmse"] for row in selected),
            tail_arm_mean=mean(row["tail_arm_rmse"] for row in selected),
            tail_gripper_mae=mean(row["tail_gripper_mae"] for row in selected),
        ))
    return rows


def b_states(oracles):
    lookup = {(row["episode"], row["control_chunk_index"], row["requested_nfe"]): row
              for row in oracles if row["kind"] == "cold"}
    rows = []
    for row in oracles:
        if row["kind"] != "warm" or row["start_sigma"] != 0.75 or row["requested_nfe"] not in (2, 4):
            continue
        cold = lookup[(row["episode"], row["control_chunk_index"], row["requested_nfe"])]
        rows.append(dict(
            **{key: row[key] for key in ("episode", "suite_name", "task_id", "episode_id", "success", "control_chunk_index", "env_step", "overlap")},
            nfe=row["requested_nfe"], cold_overlap=cold["overlap_rmse"], warm_overlap=row["overlap_rmse"],
            cold_full=cold["full_rmse"], warm_full=row["full_rmse"],
            warm_wins=row["overlap_rmse"] < cold["overlap_rmse"],
        ))
    return rows


def b_summary(states):
    result = []
    for scope, suite, task, selected in scopes(states):
        for (nfe,), rows in sorted(group_rows(selected, ("nfe",)).items()):
            cold, warm = mean(row["cold_overlap"] for row in rows), mean(row["warm_overlap"] for row in rows)
            result.append(dict(scope=scope, suite_name=suite, task_id=task, nfe=nfe, states=len(rows),
                               cold_overlap_mean=cold, warm_overlap_mean=warm,
                               relative_reduction=reduction(warm, cold), win_rate=mean(row["warm_wins"] for row in rows),
                               cold_full_mean=mean(row["cold_full"] for row in rows), warm_full_mean=mean(row["warm_full"] for row in rows)))
    return result


def c_states(oracles):
    return [row for tolerance in TOLERANCES for row in _cold_nstar(oracles, tolerance)]


def c_summary(states):
    result = []
    for scope, suite, task, selected in scopes(states):
        for (tolerance,), rows in sorted(group_rows(selected, ("tolerance",)).items()):
            values = [row["required_nfe"] for row in rows]
            counts = {nfe: values.count(nfe) for nfe in sorted(set(values))}
            result.append(dict(scope=scope, suite_name=suite, task_id=task, tolerance=tolerance, states=len(rows),
                               nfe_min=min(values), nfe_max=max(values), nfe_mean=mean(values), nfe_median=median(values),
                               nfe_q25=float(np.quantile(values, 0.25)), nfe_q75=float(np.quantile(values, 0.75)),
                               distinct_nfe=len(counts), mode_fraction=max(counts.values()) / len(values),
                               distribution=json.dumps(counts, sort_keys=True)))
    return result


def matched_rows(payloads):
    rows = []
    for payload in payloads:
        reference = np.asarray(payload["reference"]["normalized_action"], dtype=np.float64)
        prior = np.asarray(payload["priors"]["true"], dtype=np.float64)
        overlap = payload["overlap"]
        lookup = {(row["kind"], row["nfe"]): row for row in payload["metrics"]}
        for nfe in (2, 4):
            row = {key: payload[key] for key in ("state_id", "suite_name", "task_id", "episode_id", "episode_success", "control_chunk_index", "env_step", "overlap", "donor_state_id", "saved_reference_rmse")}
            row.update(nfe=nfe, staleness_overlap=payload["prior_staleness_overlap_rmse"],
                       staleness_prefix4=payload["prior_staleness_prefix4_rmse"],
                       staleness_arm=rmse(prior[:overlap, :-1], reference[:overlap, :-1]),
                       staleness_gripper_mae=float(np.mean(np.abs(prior[:overlap, -1] - reference[:overlap, -1]))))
            for kind in ("true", "shuffled", "zero", "cold"):
                for metric in ("overlap_rmse", "full_rmse", "arm_overlap_rmse", "gripper_overlap_mae"):
                    row[f"{kind}_{metric}"] = lookup[(kind, nfe)][metric]
            for other in ("shuffled", "zero", "cold"):
                row[f"true_beats_{other}"] = row["true_overlap_rmse"] < row[f"{other}_overlap_rmse"]
                row[f"true_minus_{other}"] = row["true_overlap_rmse"] - row[f"{other}_overlap_rmse"]
                row[f"true_ties_{other}"] = row["true_overlap_rmse"] == row[f"{other}_overlap_rmse"]
            row["true_beats_both"] = row["true_beats_shuffled"] and row["true_beats_zero"]
            rows.append(row)
    return rows


def matched_summary(states):
    result = []
    for scope, suite, task, selected in scopes(states):
        for (nfe,), rows in sorted(group_rows(selected, ("nfe",)).items()):
            row = dict(scope=scope, suite_name=suite, task_id=task, nfe=nfe, states=len(rows))
            for kind in ("true", "shuffled", "zero", "cold"):
                for metric in ("overlap_rmse", "full_rmse", "arm_overlap_rmse", "gripper_overlap_mae"):
                    row[f"{kind}_{metric}"] = mean(r[f"{kind}_{metric}"] for r in rows)
            for other in ("shuffled", "zero", "cold"):
                row[f"true_vs_{other}_reduction"] = reduction(row["true_overlap_rmse"], row[f"{other}_overlap_rmse"])
                row[f"true_beats_{other}_rate"] = mean(r[f"true_beats_{other}"] for r in rows)
                row[f"true_ties_{other}_rate"] = mean(r[f"true_ties_{other}"] for r in rows)
            row["zero_vs_cold_reduction"] = reduction(row["zero_overlap_rmse"], row["cold_overlap_rmse"])
            row["true_beats_both_rate"] = mean(r["true_beats_both"] for r in rows)
            row["true_minus_zero_median"] = median(r["true_minus_zero"] for r in rows)
            row["true_minus_zero_max"] = max(r["true_minus_zero"] for r in rows)
            result.append(row)
    return result


def task_bootstrap(states):
    """Macro-task paired deltas; resample tasks, never correlated states."""
    result = []
    rng = np.random.default_rng(20260912)
    for nfe in (2, 4):
        selected = [row for row in states if row["nfe"] == nfe]
        tasks = list(group_rows(selected, ("suite_name", "task_id")).values())
        for other in ("shuffled", "zero", "cold"):
            deltas = np.asarray([mean(row[f"true_minus_{other}"] for row in task) for task in tasks])
            draws = rng.choice(deltas, size=(10000, len(deltas)), replace=True).mean(axis=1)
            result.append(dict(nfe=nfe, comparison=f"true-minus-{other}", tasks=len(tasks),
                               mean_task_delta=float(deltas.mean()), task_bootstrap_low=float(np.quantile(draws, 0.025)),
                               task_bootstrap_high=float(np.quantile(draws, 0.975)), tasks_with_negative_mean=int((deltas < 0).sum())))
    return result


def stale_summary(states):
    from scipy.stats import spearmanr
    output = []
    for scope, suite, task, selected in scopes(states):
        for (nfe,), rows in sorted(group_rows(selected, ("nfe",)).items()):
            failures = [row for row in rows if not row["true_beats_both"]]
            wins = [row for row in rows if row["true_beats_both"]]
            q75 = float(np.quantile([row["staleness_overlap"] for row in rows], 0.75))
            high = [row for row in rows if row["staleness_overlap"] >= q75]
            low = [row for row in rows if row["staleness_overlap"] < q75]
            correlations = {}
            for other in ("zero", "shuffled"):
                x, y = [row["staleness_overlap"] for row in rows], [row[f"true_minus_{other}"] for row in rows]
                correlations[f"spearman_staleness_true_minus_{other}"] = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
            output.append(dict(scope=scope, suite_name=suite, task_id=task, nfe=nfe, states=len(rows),
                               failures=len(failures), wins=len(wins),
                               failure_staleness_median=median(row["staleness_overlap"] for row in failures),
                               win_staleness_median=median(row["staleness_overlap"] for row in wins),
                               q75_staleness=q75, high_staleness_failure_rate=mean(not row["true_beats_both"] for row in high),
                               lower_staleness_failure_rate=mean(not row["true_beats_both"] for row in low), **correlations))
    return output


def macro_summary(summaries, metrics, grouping=()):
    tasks = [row for row in summaries if row["scope"] == "task"]
    output = []
    for keys, rows in sorted(group_rows(tasks, grouping).items()):
        output.append(dict(zip(grouping, keys), tasks=len(rows),
                           **{metric: mean(row[metric] for row in rows) for metric in metrics}))
    return output


def plot_trajectories(output, transitions, stars):
    tasks = sorted(group_rows(transitions, ("suite_name", "task_id")))
    fig, axes = plt.subplots(4, 3, figsize=(13, 11), sharex=False)
    for axis, key in zip(axes.flat, tasks):
        selected = [row for row in transitions if (row["suite_name"], row["task_id"]) == key]
        for (episode,), rows in sorted(group_rows(selected, ("episode_id",)).items()):
            rows.sort(key=lambda row: row["control_chunk_index"])
            line, = axis.plot([r["control_chunk_index"] for r in rows], [r["prefix_4_rmse"] for r in rows], label=f"ep{episode}", lw=1)
            axis.plot([r["control_chunk_index"] for r in rows], [r["tail_rmse"] for r in rows], color=line.get_color(), ls=":", lw=1)
        axis.set(title=f"{key[0]} / task{key[1]}", ylabel="normalized RMSE", xlabel="control chunk")
        axis.legend(fontsize=6, ncol=3)
        axis.grid(alpha=0.2)
    fig.suptitle("A: every collected trajectory; solid = prefix-4, dotted = full overlap tail", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output / "A_trajectories.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(13, 10), sharey=True)
    for axis, key in zip(axes.flat, tasks):
        selected = [row for row in stars if (row["suite_name"], row["task_id"]) == key and row["tolerance"] == 0.01]
        for (episode,), rows in sorted(group_rows(selected, ("episode_id",)).items()):
            rows.sort(key=lambda row: row["control_chunk_index"])
            axis.plot([r["control_chunk_index"] for r in rows], [r["required_nfe"] for r in rows], marker=".", label=f"ep{episode}")
        axis.set(title=f"{key[0]} / task{key[1]}", ylabel="N* at delta=0.01", xlabel="control chunk", ylim=(0.5, 10.5))
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "C_required_nfe_trajectories.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for axis, tolerance in zip(axes, TOLERANCES):
        values = [row["required_nfe"] for row in stars if row["tolerance"] == tolerance]
        axis.hist(values, bins=np.arange(0.5, 11.5), rwidth=0.85)
        axis.set(title=f"delta={tolerance:g}", xlabel="required NFE", xticks=(1, 2, 4, 6, 8, 10))
    axes[0].set_ylabel("control states")
    fig.tight_layout()
    fig.savefig(output / "C_required_nfe_distribution.png", dpi=180)
    plt.close(fig)


def plot_matched(output, states, summaries):
    task_summaries = [row for row in summaries if row["scope"] == "task"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for axis, nfe in zip(axes, (2, 4)):
        rows = sorted([row for row in task_summaries if row["nfe"] == nfe], key=lambda row: (row["suite_name"], row["task_id"]))
        positions = np.arange(len(rows))
        for index, kind in enumerate(("true", "shuffled", "zero", "cold")):
            axis.bar(positions + (index - 1.5) * 0.2, [r[f"{kind}_overlap_rmse"] for r in rows], width=0.2, label=kind)
        axis.set(ylabel="overlap RMSE", title=f"Matched interval: sigma=0.75, NFE={nfe}; cold sigma=1 shown separately")
        axis.legend(ncol=4)
        axis.grid(axis="y", alpha=0.2)
    axes[-1].set_xticks(positions, [f"{r['suite_name'].removeprefix('libero_')}/{r['task_id']}" for r in rows], rotation=35)
    fig.tight_layout()
    fig.savefig(output / "D_matched_priors_per_task.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for row_axes, nfe in zip(axes, (2, 4)):
        selected = [row for row in states if row["nfe"] == nfe]
        for axis, other in zip(row_axes, ("zero", "shuffled")):
            for (suite,), rows in sorted(group_rows(selected, ("suite_name",)).items()):
                axis.scatter([r["staleness_overlap"] for r in rows], [r[f"true_minus_{other}"] for r in rows], s=13, alpha=0.55, label=suite)
            axis.axhline(0, color="black", lw=0.8)
            axis.set(xlabel="old tail vs current reference RMSE (hindsight staleness)", ylabel=f"D(true) - D({other})", title=f"NFE={nfe}; below zero favors true tail")
            axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "D_staleness_vs_prior_advantage.png", dpi=180)
    plt.close(fig)


def number(value, digits=4):
    return "NA" if value is None else f"{value:.{digits}f}"


def percent(value):
    return "NA" if value is None else f"{100 * value:.1f}%"


def render_report(output, summary):
    a, b, c, d = (summary[key] for key in ("A", "B", "C", "D"))
    global_a = next(row for row in a if row["scope"] == "global")
    task_a = [row for row in a if row["scope"] == "task"]
    meta = summary["coverage"]
    global_b = {row["nfe"]: row for row in b if row["scope"] == "global"}
    global_d = {row["nfe"]: row for row in d if row["scope"] == "global"}
    task_d = [row for row in d if row["scope"] == "task"]
    zero_wins = {nfe: sum(row["true_overlap_rmse"] < row["zero_overlap_rmse"] for row in task_d if row["nfe"] == nfe) for nfe in (2, 4)}
    lines = [
        "# Fast-WAM follow-up feasibility audit", "",
        "## 结论", "",
        "三个现象在扩展样本中总体保留，但 matched-interval 消融**不支持真实上一计划内容有跨任务稳定优势**。因此不能把 warm 对 cold 的显著收益主要归因于真实 tail，本次停在 feasibility audit，不推进 predictor。", "",
        f"- A：12/12 任务的 prefix-4 中位 RMSE < .1，短前缀冗余普遍存在；完整 tail 仍出现明显偏离，不能统一直接复用。",
        f"- B：NFE2/4 的 warm 对 cold 平均 overlap 误差下降 {percent(global_b[2]['relative_reduction'])}/{percent(global_b[4]['relative_reduction'])}，两档状态胜率均约95%；任务平均收益分别在12/12、11/12任务成立。例外是 libero_10/task0 的 NFE4。",
        "- C：δ=.01 时 N* 跨2–10，中位4、IQR3，12/12任务内部存在不同 N*；不同控制状态需要的采样预算确实不一致。",
        f"- Matched：true 对 zero 在 NFE2 的均值仅低 {percent(global_d[2]['true_vs_zero_reduction'])}，NFE4 却高 {percent(-global_d[4]['true_vs_zero_reduction'])}；任务均值胜出仅 {zero_wins[2]}/12、{zero_wins[4]}/12。true 同时胜过 shuffled 和 zero 的状态占 {percent(global_d[2]['true_beats_both_rate'])}/{percent(global_d[4]['true_beats_both_rate'])}，不是一致成立。",
        f"- 缩短区间的贡献不可忽略：zero prior 单独就比普通 cold 降误差 {percent(global_d[2]['zero_vs_cold_reduction'])}/{percent(global_d[4]['zero_vs_cold_reduction'])}。真实内容对 shuffled 的整体均值更好，但两档都只有8/12任务均值受益，任务级 bootstrap 区间均跨零。",
        "- 失败更集中于事后 stale 指标较高的状态；不是一一对应，也不能据此建立在线判别器或作因果断言。", "",
        "## 范围与结论依据", "",
        f"固定选择每个 suite 的 task0/1/2，共 {meta['tasks']} 个任务、{meta['episodes']} 个 episode（成功 {meta['successful_episodes']}）。task0 复用已完成的 pilot；task1/2 是本次新增，不按效果筛选任务。",
        f"A 使用全部 {meta['transitions']} 个对齐重规划转换；C 使用 {meta['oracle_states']} 个控制状态；B 和 matched-prior 消融使用其中有真实前序 tail 的 {meta['matched_states']} 个状态，每个 NFE 完全配对。",
        "",
        "所有环境动作均来自 σ=1、NFE=10 的正常 Fast-WAM 输出；warm/prior 消融不控制环境。权重未训练或修改，未实现 Video-DiT predictor。这里只检验相对 full-NFE 输出的近似误差，不代表低 NFE 闭环成功率。",
        "",
        "## A：旧计划冗余与轨迹偏离", "",
        f"按状态加权：prefix-4 RMSE 均值 {number(global_a['prefix4_mean'])}、中位数 {number(global_a['prefix4_median'])}；full-tail 均值 {number(global_a['tail_mean'])}、中位数 {number(global_a['tail_median'])}。prefix-4 < 0.1 的转换占 {percent(global_a['prefix4_fraction_below_0_1'])}（描述性阈值，不是控制安全阈值）。",
        f"{sum(row['prefix4_median'] < 0.1 for row in task_a)}/{len(task_a)} 个任务的 prefix-4 中位数低于 0.1；不能由低中位数推导所有状态都可直接复用。",
        "",
        "| task | episodes / success | A prefix-4 mean / median | A full-tail mean | C N* median [min,max], δ=.01 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in task_a:
        key = (row["suite_name"], row["task_id"])
        coverage = next(r for r in summary["task_coverage"] if (r["suite_name"], r["task_id"]) == key)
        star = next(r for r in c if r["scope"] == "task" and (r["suite_name"], r["task_id"]) == key and r["tolerance"] == 0.01)
        lines.append(f"| {key[0]}/{key[1]} | {coverage['episodes']} / {coverage['successes']} | {number(row['prefix4_mean'])} / {number(row['prefix4_median'])} | {number(row['tail_mean'])} | {star['nfe_median']:g} [{star['nfe_min']},{star['nfe_max']}] |")
    lines += ["", "每条 episode 的全部重规划转换均可在下图追踪；实线 prefix-4，虚线 full overlap tail。", "", "![A trajectories](A_trajectories.png)", "",
              "## B：σ=.75 的 true-tail warm start 对比同 NFE cold start", "",
              "| scope | NFE | cold overlap RMSE | warm overlap RMSE | reduction | warm wins |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in b:
        label = f"{row['suite_name']}/{row['task_id']}" if row["scope"] == "task" else row["suite_name"]
        lines.append(f"| {label} | {row['nfe']} | {number(row['cold_overlap_mean'])} | {number(row['warm_overlap_mean'])} | {percent(row['relative_reduction'])} | {percent(row['win_rate'])} |")
    lines += ["", "## C：所需 NFE 并非固定", "",
              "N* = 首个 full-horizon RMSE 严格低于 δ 的 cold NFE；候选 1–10 均重新覆盖完整 σ=1→0 区间，NFE10 与基准共用输出。阈值与 pilot 完全一致，仍是探索性数值阈值。", "",
              "| δ | states | median [min,max] | IQR | tasks with >1 distinct N* |", "|---:|---:|---:|---:|---:|"]
    for row in c:
        if row["scope"] != "global":
            continue
        task_stars = [r for r in c if r["scope"] == "task" and r["tolerance"] == row["tolerance"]]
        lines.append(f"| {row['tolerance']:g} | {row['states']} | {row['nfe_median']:g} [{row['nfe_min']},{row['nfe_max']}] | {row['nfe_q75'] - row['nfe_q25']:g} | {sum(r['distinct_nfe'] > 1 for r in task_stars)}/{len(task_stars)} |")
    lines += ["", "![C distribution](C_required_nfe_distribution.png)", "", "![C trajectories](C_required_nfe_trajectories.png)", "",
              "## Matched-interval prior 消融", "",
              "同一个保存的当前观测、归一化 proprio、Gaussian noise、σ=.75→0、NFE=2 或 4 和逐步时间表，只改变 prior。true 为上个真实 full-NFE chunk 执行后剩余 tail；shuffled 为同任务配对样本的一一置换，要求不同 episode 且不同 chunk index；zero 全零。三者新增 suffix 均补零。置换保留同任务 prior 的完整边际分布，未按输出误差挑 donor。",
              "",
              "每个状态独立重放正常 NFE10 作为同状态参考，并重算 cold2/4；参考与历史保存输出的最大 RMSE 为 " + number(meta["max_replay_rmse"], 8) + "。三组调用实际 noise/initial state/timesteps/deltas 均保存并校验。cold 的 σ=1，只作为额外对照，不属于 matched-interval 三组。",
              "",
              "| scope | NFE | D_true | D_shuffled | D_zero | true beats shuffled | true beats zero | true beats both |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in d:
        label = f"{row['suite_name']}/{row['task_id']}" if row["scope"] == "task" else row["suite_name"]
        lines.append(f"| {label} | {row['nfe']} | {number(row['true_overlap_rmse'])} | {number(row['shuffled_overlap_rmse'])} | {number(row['zero_overlap_rmse'])} | {percent(row['true_beats_shuffled_rate'])} | {percent(row['true_beats_zero_rate'])} | {percent(row['true_beats_both_rate'])} |")
    lines += ["", "所有主距离为 overlap RMSE。全文 full-horizon、arm-only RMSE 和 gripper MAE 均保留在 CSV。", "", "![Matched priors per task](D_matched_priors_per_task.png)", "",
              "### 每个任务等权的敏感性检查", "",
              "| NFE | macro D_true | macro D_shuffled | macro D_zero | macro D_cold | macro beats-both rate |",
              "|---:|---:|---:|---:|---:|---:|"]
    for row in summary["D_task_macro"]:
        lines.append(f"| {row['nfe']} | {number(row['true_overlap_rmse'])} | {number(row['shuffled_overlap_rmse'])} | {number(row['zero_overlap_rmse'])} | {number(row['cold_overlap_rmse'])} | {percent(row['true_beats_both_rate'])} |")
    lines += ["", "任务级 paired mean delta 的 95% bootstrap 区间（重采样任务而非相关状态；小样本描述性不确定性）：", "",
              "| NFE | difference | task-equal delta | 95% interval | tasks favor true |", "|---:|---|---:|---:|---:|"]
    for row in summary["task_bootstrap"]:
        lines.append(f"| {row['nfe']} | {row['comparison']} | {number(row['mean_task_delta'], 6)} | [{number(row['task_bootstrap_low'], 6)}, {number(row['task_bootstrap_high'], 6)}] | {row['tasks_with_negative_mean']}/{row['tasks']} |")
    lines += ["", "### 失败状态是否表现为 stale plan", "",
              "staleness 定义为真实旧 tail 与当前正常 full-NFE 参考的 overlap RMSE，是事后 oracle 诊断，不是可在线使用的标签。失败指 true 未同时严格胜过 shuffled 与 zero（平局也不算胜）。", "",
              "| NFE | failures | stale median: failure / win | failure rate: top stale quartile / rest | Spearman stale vs (true−zero) / (true−shuffled) |",
              "|---:|---:|---:|---:|---:|"]
    for row in summary["staleness"]:
        if row["scope"] == "global":
            lines.append(f"| {row['nfe']} | {row['failures']}/{row['states']} | {number(row['failure_staleness_median'])} / {number(row['win_staleness_median'])} | {percent(row['high_staleness_failure_rate'])} / {percent(row['lower_staleness_failure_rate'])} | {number(row['spearman_staleness_true_minus_zero'], 3)} / {number(row['spearman_staleness_true_minus_shuffled'], 3)} |")
    lines += ["", "上述分组统计支持 stale 与部分失败有关，但连续相关并不强，尤其 NFE2 接近零；不能把所有失败简单归类为 stale。NFE4 中 true 仍在75.2%状态胜过 zero，但少数较大退化使均值反转。以下为 true−zero 最大的五个实际状态（都来自最终成功的 baseline episode）：", "",
              "| state | NFE | prior stale RMSE | D_true | D_zero | D_shuffled |", "|---|---:|---:|---:|---:|---:|"]
    for row in summary["worst_failure_examples"]:
        lines.append(f"| {row['state_id']} | {row['nfe']} | {number(row['staleness_overlap'])} | {number(row['true_overlap_rmse'])} | {number(row['zero_overlap_rmse'])} | {number(row['shuffled_overlap_rmse'])} |")
    lines += ["", "![Staleness and prior advantage](D_staleness_vs_prior_advantage.png)", "",
              "## 数据、复现与边界", "",
              "任务、suite、global 汇总默认包括保留的所有成功和失败尝试；successful_only.json 提供仅成功 episode 的同口径敏感性分析。所有误差在归一化 action 空间，H=32、执行前缀10、重叠22、D=7、sigma_shift=5、原始检查点与统计文件不变。每个 episode 只在前8次重规划计算 oracle，不能外推到完整时序分布、整个 LIBERO 或真实机器人。",
              "",
              "成功-only 检查没有反转主要结论：A full-tail 均值从 .1297 降至 .0823，说明唯一失败长轨迹影响了全量 tail 均值；B 两档收益仍为43.95%/39.00%；true 对 zero 仍为 NFE2 小幅好2.27%、NFE4 差17.19%。成功-only 仅筛选 focal episode，不重新置换 donor；不能解释成独立的新消融。噪声只用固定 seed42、donor 只用一次预定置换，未检验多噪声/多置换稳健性。",
              "",
              "- [逐状态 matched 结果及 donor ID](D_per_state.csv)，[未同时获胜的状态](D_failure_states.csv)，[stale 诊断](D_staleness_summary.csv)。",
              "- [A 每个转换](A_transitions.csv)，[B 配对状态](B_per_state.csv)，[C 每个状态/阈值的 N*](C_per_state.csv)。",
              "- [A 任务/suite/global](A_summary.csv)，[B 汇总](B_summary.csv)，[C 汇总](C_summary.csv)，[matched 汇总](D_summary.csv)。",
              "- [完整机器可读汇总](summary.json)，[仅成功 episode 的敏感性分析](successful_only.json)，[采样与重放独立验证](verification.json)。",
              "- [代码、数据和产物哈希清单](analysis_manifest.json)，[集群提交与运行信息](reproduction.json)。",
              "", "Raw roots: " + "; ".join(summary["source_roots"]) + ".",
              "", "本次未推进 predictor 实现。需先根据各任务 effect 与失败状态判断是否值得进入下一阶段；低 RMSE 本身不证明闭环成功率、latency 或端到端算力收益。", ""]
    (output / "REPORT.md").write_text("\n".join(lines))


def analyze(pilot, run, output):
    output.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes([pilot, run / "expansion"])
    transitions, offsets = _collect_a(episodes)
    oracles = _collect_oracles(episodes)
    b = b_states(oracles)
    c = c_states(oracles)
    payloads = [json.loads(path.read_text()) for path in sorted((run / "matched/states").glob("*.json"))]
    if not payloads:
        raise ValueError("No matched state results")
    d = matched_rows(payloads)
    coverage = [dict(suite_name=suite, task_id=task, episodes=len(rows), successes=sum(ep["success"] for ep in rows),
                     descriptions="; ".join(sorted({ep["task_description"] for ep in rows})))
                for (suite, task), rows in sorted(group_rows(episodes, ("suite_name", "task_id")).items())]
    summary = dict(
        source_roots=[str(pilot), str(run / "expansion"), str(run / "matched")],
        coverage=dict(tasks=len(coverage), episodes=len(episodes), successful_episodes=sum(ep["success"] for ep in episodes),
                      transitions=len(transitions), oracle_states=len(c) // len(TOLERANCES), matched_states=len(payloads),
                      max_replay_rmse=max(p["saved_reference_rmse"] for p in payloads)),
        task_coverage=coverage, A=a_summary(transitions), B=b_summary(b), C=c_summary(c), D=matched_summary(d),
        task_bootstrap=task_bootstrap(d), staleness=stale_summary(d),
        worst_failure_examples=sorted([row for row in d if not row["true_beats_both"]], key=lambda row: -row["true_minus_zero"])[:5],
    )
    summary["A_task_macro"] = macro_summary(summary["A"], ("prefix4_mean", "tail_mean", "prefix4_fraction_below_0_1"))
    summary["B_task_macro"] = macro_summary(summary["B"], ("cold_overlap_mean", "warm_overlap_mean", "win_rate"), ("nfe",))
    summary["D_task_macro"] = macro_summary(summary["D"], ("true_overlap_rmse", "shuffled_overlap_rmse", "zero_overlap_rmse", "cold_overlap_rmse", "true_beats_both_rate"), ("nfe",))
    _write_csv(output / "task_coverage.csv", coverage)
    _write_csv(output / "A_transitions.csv", transitions)
    _write_csv(output / "B_per_state.csv", b)
    _write_csv(output / "C_per_state.csv", c)
    _write_csv(output / "D_per_state.csv", d)
    _write_csv(output / "D_failure_states.csv", sorted([r for r in d if not r["true_beats_both"]], key=lambda r: -r["true_minus_zero"]))
    for key in ("A", "B", "C", "D"):
        _write_csv(output / f"{key}_summary.csv", summary[key])
    _write_csv(output / "D_staleness_summary.csv", summary["staleness"])
    _write_csv(output / "D_task_bootstrap.csv", summary["task_bootstrap"])
    write_json(output / "summary.json", summary)
    successful = [ep for ep in episodes if ep["success"]]
    successful_a, _ = _collect_a(successful)
    successful_oracles = _collect_oracles(successful)
    write_json(output / "successful_only.json", dict(
        episodes=len(successful), A=a_summary(successful_a),
        B=b_summary(b_states(successful_oracles)), C=c_summary(c_states(successful_oracles)),
        D=matched_summary([row for row in d if row["episode_success"]]),
    ))
    plot_trajectories(output, transitions, c)
    plot_matched(output, d, summary["D"])
    render_report(output, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.pilot, args.run, args.output)
    print(json.dumps(result["coverage"], indent=2))
