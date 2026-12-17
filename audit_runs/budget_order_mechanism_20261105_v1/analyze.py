"""Post-hoc CPU diagnosis of the frozen dynamic-budget policy; no fitting."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
STRICT = ROOT.parent / "dynamic_budget_strict_20261104_v1"
VALUE = ROOT.parent / "dynamic_budget_value_20261103_v1"
sys.path.insert(0, str(STRICT))
import evaluate as old
import strict_governor as sg


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def exact_histogram_assignment(objective, histogram, costs, target):
    """Minimize additive objective with exact histogram and every prefix feasible.

    This is an offline diagnostic: every current/future score is supplied.
    It is not a causal deployable allocation rule, even for predicted scores.
    """
    objective = np.asarray(objective, dtype=float)
    histogram = tuple(map(int, histogram))
    dp = {(0, 0, 0): (0., ())}
    for t, row in enumerate(objective, 1):
        nxt = {}
        for counts, (value, choices) in dp.items():
            for arm in range(3):
                if counts[arm] == histogram[arm]:
                    continue
                new = list(counts)
                new[arm] += 1
                new = tuple(new)
                if sum(n * c for n, c in zip(new, costs)) > target * t:
                    continue
                candidate = value + row[arm]
                if new not in nxt or candidate < nxt[new][0]:
                    nxt[new] = (candidate, choices + (arm,))
        dp = nxt
    value, choices = dp[histogram]
    choices = np.asarray(choices, dtype=int)
    assert np.array_equal(np.bincount(choices, minlength=3), histogram)
    assert sg.prefix_feasible(choices, costs, target)
    assert np.isclose(objective[np.arange(len(choices)), choices].sum(), value, atol=1e-12)
    return choices


def validate_solver():
    """Independent exhaustive check with negative scores and binding prefixes."""
    rng = np.random.default_rng(751)
    for target in (138, 150):
        objective = rng.normal(size=(6, 3))
        histogram = (3, 2, 1) if target == 138 else (2, 2, 2)
        multiset = sum(([arm] * count for arm, count in enumerate(histogram)), [])
        feasible = [x for x in set(itertools.permutations(multiset))
                    if sg.prefix_feasible(x, [124, 138, 165], target)]
        assert feasible
        actual = exact_histogram_assignment(objective, histogram, [124, 138, 165], target)
        expected = min(objective[np.arange(6), x].sum() for x in feasible)
        assert np.isclose(objective[np.arange(6), actual].sum(), expected)


def decision_summary(errors, choices, costs):
    vals = errors[np.arange(len(errors)), choices]
    return dict(mean_rmse=float(vals.mean()), mean_calls=float(costs[choices].mean()),
                histogram=np.bincount(choices, minlength=3).tolist(), choices=choices.tolist())


def pairwise_quality(gains, errors):
    out = {}
    for low, high in ((0, 1), (1, 2), (0, 2)):
        predicted = gains[:, high] - gains[:, low]
        actual = errors[:, low] - errors[:, high]
        order_agrees = np.sign(predicted[:, None] - predicted[None, :]) == np.sign(actual[:, None] - actual[None, :])
        pairs = np.triu(np.ones_like(order_agrees, dtype=bool), 1)
        out[f"{[124, 138, 165][low]}_to_{[124, 138, 165][high]}"] = dict(
            pearson=float(np.corrcoef(predicted, actual)[0, 1]),
            sign_accuracy=float(np.mean((predicted > 0) == (actual > 0))),
            pairwise_order_agreement=float(np.mean(order_agrees[pairs])),
            predicted_mean_gain=float(predicted.mean()), actual_mean_gain=float(actual.mean()))
    return out


def replay_many(utilities, errors, costs, orders, target):
    """Vectorized frozen greedy governor for many metadata-only orders."""
    orders = np.asarray(orders, dtype=int)
    m, n = orders.shape
    spent = np.zeros(m, dtype=int)
    values = np.zeros(m)
    forced = np.zeros(m, dtype=int)
    chosen_matrix = np.empty((m, n), dtype=np.int8)
    preferred = utilities.argmax(axis=1)
    for t in range(n):
        state = orders[:, t]
        available = target * (t + 1) - spent
        scores = np.where(costs[None, :] <= available[:, None], utilities[state], -np.inf)
        chosen = scores.argmax(axis=1)
        chosen_matrix[:, t] = chosen
        spent += costs[chosen]
        assert np.all(spent <= target * (t + 1))
        values += errors[state, chosen]
        forced += chosen != preferred[state]
    values /= n
    spent = spent / n
    for row in [*range(min(10, m)), m - 1]:
        independently_selected, _ = sg.replay(utilities[orders[row]], costs, target)
        assert np.array_equal(independently_selected, chosen_matrix[row])
        assert np.isclose(errors[orders[row], independently_selected].mean(), values[row])
    # Same global histogram expectation exactly preserves each realization's
    # actual cost, but has no per-prefix feasibility conditioning.
    random_expected = errors.mean(axis=0)[chosen_matrix].mean(axis=1)
    result = dict(orders=m, mean_rmse=float(values.mean()),
        rmse_order_interval95=np.quantile(values, [.025, .975]).tolist(),
        rmse_min_max=[float(values.min()), float(values.max())],
        mean_calls=float(spent.mean()), calls_order_interval95=np.quantile(spent, [.025, .975]).tolist(),
        mean_forced=float(forced.mean()),
        fraction_worse_than_static138=float(np.mean(values > errors[:, 1].mean())),
        mean_delta_vs_same_hist_unconditioned_random=float(np.mean(values - random_expected)),
        fraction_better_than_same_hist_unconditioned_random=float(np.mean(values < random_expected)),
        random_control_caveat="Exact same total-cost/global histogram expectation; does not enforce prefix feasibility; descriptive only.",
        uncertainty="Distribution over fixed exposed states and orders; NOT generalization confidence intervals.")
    return result, values, spent


def main():
    validate_solver()
    old.verify_protocol(STRICT)
    protocol = read(STRICT / "PROTOCOL.json")
    original = read(STRICT / "RESULTS.json")
    fit = read(VALUE / "fit/FIT.json")
    module = old.frozen_module(VALUE)
    costs = np.asarray(fit["candidate_costs"], dtype=int)
    outputs = {}
    csv_rows = []
    for dataset, folder in (("development", "development_dataset"), ("exposed_test", "test_dataset")):
        meta = read(VALUE / folder / "DATASET.json")
        rows = meta["states"]
        ids = [old.state_id(row) for row in rows]
        tasks = np.asarray([sg.task_name(row) for row in rows])
        arm_idx = [meta["candidate_names"].index(name) for name in fit["candidate_names"]]
        with np.load(VALUE / folder / "DATASET.npz", allow_pickle=False) as arrays:
            errors = arrays["rmse8"][:, arm_idx]
            features = {key: arrays[key].copy() for key in ("input", "prefix", "world", "motion")}
        n = len(rows)
        out = dict(rows=n, tasks=len(set(tasks)), orders={}, predictor_diagnostics={})
        for method in ("input_only", "prefix_control", "plus_world"):
            gains = old.utilities_for(module, fit, features, method, 150, n, 0)
            gains += fit["policy_configs"][method]["150"]["penalty"] * costs
            if dataset == "exposed_test":
                out["predictor_diagnostics"][method] = pairwise_quality(gains, errors)
            else:
                # These development rows include fitting rows: separate them.
                for split in sorted({row["split"] for row in rows}):
                    sel = np.asarray([row["split"] == split for row in rows])
                    out["predictor_diagnostics"][f"{method}/{split}"] = pairwise_quality(gains[sel], errors[sel])
        if dataset == "development":
            outputs[dataset] = out
            continue
        world_choices = {}
        for order_name, spec in protocol["datasets"][dataset]["orders"].items():
            order = np.asarray(spec["indices"], dtype=int)
            local_errors = errors[order]
            out["orders"][order_name] = {}
            for target in (138, 150):
                for method in ("input_only", "prefix_control", "plus_world"):
                    utility = old.utilities_for(module, fit, features, method, target, n, 0)[order]
                    choices, trace = sg.replay(utility, costs, target)
                    expected = original["datasets"][dataset]["methods"][f"{order_name}/{method}@{target}"]
                    actual = decision_summary(local_errors, choices, costs)
                    assert abs(actual["mean_rmse"] - expected["mean_rmse"]) < 1e-14
                    assert actual["histogram"] == expected["histogram"]
                    preferred = utility.argmax(axis=1)
                    prefer_errors = local_errors[np.arange(n), preferred]
                    choice_errors = local_errors[np.arange(n), choices]
                    forced = preferred != choices
                    hist = actual["histogram"]
                    pred_assignment = exact_histogram_assignment(-utility, hist, costs, target)
                    true_assignment = exact_histogram_assignment(local_errors, hist, costs, target)
                    actual.update(unconstrained=decision_summary(local_errors, preferred, costs),
                        forced_count=int(forced.sum()), governor_error_delta=float(np.mean(choice_errors - prefer_errors)),
                        harmful_forced_count=int(np.sum((choice_errors > prefer_errors) & forced)),
                        beneficial_forced_count=int(np.sum((choice_errors < prefer_errors) & forced)),
                        harmful_forced_error_delta=float(np.maximum(choice_errors-prefer_errors, 0).sum()/n),
                        beneficial_forced_error_delta=float(np.minimum(choice_errors-prefer_errors, 0).sum()/n),
                        unused_total_calls=int(target*n-costs[choices].sum()),
                        exact_histogram_predicted_offline=decision_summary(local_errors,pred_assignment,costs),
                        exact_histogram_oracle_offline=decision_summary(local_errors,true_assignment,costs),
                        offline_assignment_scope="Both use all future features or labels; only same histogram/cost and prefix feasibility are controlled. Not online policies.",
                        per_task={task:dict(mean_rmse=float(choice_errors[tasks[order]==task].mean()),
                            governor_error_delta_global_mean=float((choice_errors-prefer_errors)[tasks[order]==task].sum()/n),
                            forced_count=int(forced[tasks[order]==task].sum())) for task in sorted(set(tasks))})
                    actual["per_selected_arm"] = {}
                    for arm, cost in enumerate(costs):
                        group = choices == arm
                        actual["per_selected_arm"][str(cost)] = dict(count=int(group.sum()),
                            forced_count=int((group & forced).sum()),
                            selected_error_global_mean=float(choice_errors[group].sum()/n),
                            governor_error_delta_global_mean=float((choice_errors-prefer_errors)[group].sum()/n))
                    actual["forced_unforced_partition"] = {
                        label:dict(count=int(group.sum()), selected_error_global_mean=float(choice_errors[group].sum()/n),
                                   governor_error_delta_global_mean=float((choice_errors-prefer_errors)[group].sum()/n))
                        for label,group in (("forced",forced),("unforced",~forced))}
                    out["orders"][order_name][f"{method}@{target}"] = actual
                    if method == "plus_world" and target == 150:
                        world_choices[order_name] = np.empty(n, dtype=int)
                        world_choices[order_name][order] = choices
                        for t, state in enumerate(order):
                            csv_rows.append(dict(order=order_name, position=t, state_id=ids[state],
                                task=tasks[state], chosen_calls=int(costs[choices[t]]), preferred_calls=int(costs[preferred[t]]),
                                forced=bool(forced[t]), rmse8=float(choice_errors[t]),
                                governor_rmse_contribution=float((choice_errors[t]-prefer_errors[t])/n),
                                credit_after=trace[t]["credit_after"],
                                predicted_165_vs_138_gain=float(utility[t,2]-utility[t,1]+fit['policy_configs'][method][str(target)]['penalty']*27),
                                true_165_vs_138_gain=float(local_errors[t,1]-local_errors[t,2])))
        source, inter = world_choices["source_order"], world_choices["seeded_task_interleaved"]
        delta = errors[np.arange(n),inter]-errors[np.arange(n),source]
        out["world150_order_difference"] = dict(mean_rmse_delta=float(delta.mean()),
            mean_calls_delta=float(np.mean(costs[inter]-costs[source])),
            changed_states=[dict(state_id=ids[i],task=tasks[i], source_calls=int(costs[source[i]]),
                interleaved_calls=int(costs[inter[i]]), rmse_delta=float(delta[i]),
                global_mean_contribution=float(delta[i]/n), fraction_of_total_delta=float(delta[i]/delta.sum()))
                for i in np.flatnonzero(source!=inter)])
        # Fixed seed and exhaustive task-block ordering, selected for diagnostic
        # breadth after the original result was visible, not a new test.
        rng = np.random.default_rng(20261105)
        uniform = np.asarray([rng.permutation(n) for _ in range(2000)])
        blocks = {task:np.flatnonzero(tasks==task).tolist() for task in sorted(set(tasks))}
        task_orders = np.asarray([sum((blocks[task] for task in order), [])
            for order in itertools.permutations(blocks)])
        out["expanded_order_sensitivity"] = {}
        for label, orders in (("uniform_state_2000",uniform),("all_task_block_orders_720",task_orders)):
            out["expanded_order_sensitivity"][label] = {}
            for target in (138,150):
                for method in ("input_only","prefix_control","plus_world","motion_gate"):
                    utility = old.utilities_for(module,fit,features,method,target,n,0)
                    result, values, spent = replay_many(utility,errors,costs,orders,target)
                    out["expanded_order_sensitivity"][label][f"{method}@{target}"] = result
        outputs[dataset] = out
    sources = [STRICT / name for name in ("PROTOCOL.json","RESULTS.json","per_decision.csv","evaluate.py","strict_governor.py")]
    sources += [VALUE / "budget_selectors.py",VALUE / "fit/FIT.json"]
    sources += [VALUE / folder / name for folder in ("development_dataset","test_dataset") for name in ("DATASET.json","DATASET.npz")]
    result = dict(date="2026-11-05", scope="Posthoc mechanism diagnosis on previously exposed data; no new training, GPU, SR or latency claim.",
        candidate_names=fit["candidate_names"], candidate_costs=costs.tolist(), datasets=outputs,
        source_sha256={str(path):sha(path) for path in sources}, implementation_sha256=sha(__file__),
        checks=dict(original_results_reproduced=True, prefix_constraints=True, exact_histogram_cost=True, solver_exhaustive_toy=True),
        new_order_seed=20261105)
    dump("RESULTS.json",result)
    with (ROOT / "world150_decisions.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=csv_rows[0].keys()); writer.writeheader();writer.writerows(csv_rows)
    render(result)
    dump("COMPLETE.json",dict(complete=True,files={name:sha(ROOT/name) for name in ("RESULTS.json","world150_decisions.csv","REPORT_ZH.md","analyze.py")}))
    print(json.dumps(result["datasets"]["exposed_test"]["world150_order_difference"],indent=2))


def render(result):
    test=result['datasets']['exposed_test']; changed=test['world150_order_difference']; order=test['orders']
    lines=["# 动态预算的顺序敏感性：机制定位", "",
        "本轮为已曝光24状态（6任务）的 CPU 事后诊断；复用冻结模型，不重训、不改旧实验，不把结果当新盲测。144个 development 状态只用于分开显示 train/validation 的预测诊断。", "",
        "## 核心结果", "",
        "world@150 两个顺序的无预算提议完全相同。最终差异来自账本在不同状态强制降档，但降档价值预测不准确，导致高价值刷新可能被前面低价值刷新挤占。", "",
        "| 顺序 | 实际平均调用 | 前8 RMSE | 强制降档 | 降档净误差增量 | 剩余调用额度 |", "|---|---:|---:|---:|---:|---:|"]
    for name in ('source_order','seeded_task_interleaved'):
        x=order[name]['plus_world@150'];lines.append(f"| {name} | {x['mean_calls']:.3f} | {x['mean_rmse']:.7f} | {x['forced_count']} | {x['governor_error_delta']:+.7f} | {x['unused_total_calls']} |")
    lines += ['',f"交错顺序每状态多用 {changed['mean_calls_delta']:.3f} 次调用，却增加 RMSE {changed['mean_rmse_delta']:.7f}。共7个状态的候选改变，分解如下（贡献之和等于整体差值）：",'',
        '| 状态/任务 | 原顺序→交错调用 | 对整体平均RMSE的贡献 | 占净差值 |','|---|---:|---:|---:|']
    for x in sorted(changed['changed_states'],key=lambda x:abs(x['global_mean_contribution']),reverse=True):
        lines.append(f"| {x['state_id']} / {x['task']} | {x['source_calls']}→{x['interleaved_calls']} | {x['global_mean_contribution']:+.8f} | {100*x['fraction_of_total_delta']:+.2f}% |")
    lines += ['',"test:150（grab_roller）从165降到138贡献约80%的净恶化。原顺序对 test:147 的降档实际降低误差；交错顺序保留165反而失去这部分偶然收益。因此不能把所有‘强制降档次数’等同于损失，必须看刷新所处状态的真实价值。",'',
        '## 同直方图、同实际成本的离线分解','',
        '下面两种重新分配保持原策略完整候选直方图、实际总调用和逐前缀预算约束。预测分配使用全部未来特征求最大预测收益；oracle使用全部误差标签。两者均不可在线部署，仅用于区分贪心账本与预测误差。', '',
        '| 顺序/方法 | 实际调用 | 在线贪心RMSE | 离线预测分配RMSE | 同直方图oracle RMSE |','|---|---:|---:|---:|---:|']
    for name in ('source_order','seeded_task_interleaved'):
        for method in ('input_only@150','prefix_control@150','plus_world@150'):
            x=order[name][method];lines.append(f"| {name}/{method} | {x['mean_calls']:.3f} | {x['mean_rmse']:.7f} | {x['exact_histogram_predicted_offline']['mean_rmse']:.7f} | {x['exact_histogram_oracle_offline']['mean_rmse']:.7f} |")
    oldoracle=read(STRICT/'RESULTS.json')['datasets']['exposed_test']['offline_oracles']
    a=oldoracle['source_order@150']['all_prefixes']['mean_rmse'];b=oldoracle['seeded_task_interleaved@150']['all_prefixes']['mean_rmse']
    lines += ['',f"另外，在共同150预算上，真实标签逐前缀oracle的两顺序RMSE分别为 {a:.7f}、{b:.7f}，差值仅 {b-a:+.8f}，远小于实际策略差值。两个oracle实际调用同为149.750；这说明此次大幅顺序波动主要不是该顺序下预算约束的不可避免代价。",'',
        '## 预测器是否识别刷新价值','',
        '表中评价165相对138的边际降误差；相关性与符号准确率为小样本描述。development 的 train 曾用于拟合，不能当泛化证据。','',
        '| 数据/方法 | Pearson | 正负收益判断正确率 | 状态间价值排序一致率 |','|---|---:|---:|---:|']
    for dataset in ('development','exposed_test'):
        for method,values in result['datasets'][dataset]['predictor_diagnostics'].items():
            x=values['138_to_165'];lines.append(f"| {dataset}/{method} | {x['pearson']:.3f} | {100*x['sign_accuracy']:.1f}% | {100*x['pairwise_order_agreement']:.1f}% |")
    lines += ['',"world 对 test:150 的165相对138收益预测约0.000335，实际0.002857（低估约8.52倍）；对 test:147 预测有益约0.000347，实际有害约−0.000613。因此仅加一个更聪明的余额控制器不能保证修复价值排序。",'',
        '## 扩展顺序压力检查','',
        '使用固定seed=20261105的2000个均匀状态排列，以及穷举全部720种任务块排列（块内保持原状态顺序）。这是扩大机制诊断，不是新增独立样本；95%区间描述顺序分布，不是泛化置信区间。全部策略逐前缀可行。','',
        '| 顺序集/方法 | 平均RMSE | 顺序95%区间 | 平均实际调用 | 劣于静态138比例 |','|---|---:|---:|---:|---:|']
    for name,methods in test['expanded_order_sensitivity'].items():
        for method,x in methods.items():
            lo,hi=x['rmse_order_interval95'];lines.append(f"| {name}/{method} | {x['mean_rmse']:.7f} | [{lo:.7f}, {hi:.7f}] | {x['mean_calls']:.3f} | {100*x['fraction_worse_than_static138']:.1f}% |")
    lines += ['',"不同策略实际成本不同，上表只描述各自稳定性；不能直接据其RMSE宣布同成本胜负。RESULTS.json另存每次同直方图随机期望的汇总，该扩展随机对照不带前缀可行条件，解释范围弱于原两顺序的可行随机对照。",'',
        "world@150在2000均匀状态顺序中91.25%、720任务块顺序中98.75%优于各自同全局直方图的无前缀条件随机期望；平均差分别−0.0000966、−0.0001243。这说明不能由单一交错顺序推断world特征完全没有价值。更准确的结论是有分配信号，但少数关键状态的价值估计与顺序稳定性仍不足；这些重复排列不增加独立任务样本量。",'',
        '## 下一步', '',
        '先不增加预测器。将动态预算拆为两项可检验条件：候选库提供稳定可交换的边际刷新价值；在线账本把有限额度留给高价值更新。当前第二项被第一项及价值预测噪声拖累。', '',
        '建议下一次小实验先在固定层/固定积分步上分离世界读取与动作更新：比较实际跳过世界attention读取、完整动作attention更新的成本与误差，得到更结构化的候选库。若存在可靠的单位时间收益，再在未曝光任务/episode上冻结验证在线预算规则；预先报告多种时间顺序、同实际成本对照和严格累计预算。该建议需要真实GPU算时与闭环验证，不由当前离线误差替代。', '',
        '另一条独立诊断见 ../budget_bank_diagnostic_20261105_v1/REPORT_ZH.md：124/138/165是不同位置的候选mask，更高算量不保证逐状态更低误差。本报告只说明预算分配与价值估计问题，不把位置非嵌套当作误差非单调的因果证据。', '',
        '复算：`python audit_runs/budget_order_mechanism_20261105_v1/analyze.py`。数据、模型和原严格预算实现SHA256均写入RESULTS.json；原两顺序全部12个ridge策略结果复现一致，同直方图DP在138/150预算上均通过独立小规模穷举校验。', '']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
