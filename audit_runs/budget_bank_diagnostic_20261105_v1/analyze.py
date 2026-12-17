"""Posthoc analysis of the already exposed frozen budget bank; no fitting."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "dynamic_budget_value_20261103_v1"
BANK = ["qfixed_weighted_b124", "qfixed_weighted_b138", "g50_qfixed_weighted_b165"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    schedules_path = SOURCE / "SCHEDULES.json"
    schedules = json.loads(schedules_path.read_text())
    arms = {row["name"]: row for row in schedules["arms"]}
    provenance = {str(schedules_path): sha(schedules_path), str(Path(__file__)): sha(__file__)}
    changes = []
    for lo, hi in zip(BANK, BANK[1:]):
        a, b = [~np.asarray(arms[name]["mask"], dtype=bool) for name in (lo, hi)]
        add, remove = np.argwhere(b & ~a), np.argwhere(a & ~b)
        assert len(add) - len(remove) == int(b.sum() - a.sum())
        changes.append(dict(low=lo, high=hi, additional_calls=int(b.sum() - a.sum()),
                            added_refreshes=add.tolist(), removed_refreshes=remove.tolist(),
                            nested=bool(not len(remove)),
                            per_layer_counts_nondecreasing=bool(np.all(b.sum(0) >= a.sum(0)))))
    summaries, rows = {}, []
    for directory in ("development_dataset", "test_dataset"):
        meta_path, array_path = [SOURCE / directory / name for name in ("DATASET.json", "DATASET.npz")]
        meta = json.loads(meta_path.read_text())
        assert sha(array_path) == meta["arrays_sha256"]
        assert sha(schedules_path) == meta["candidate_source_sha256"]
        provenance.update({str(meta_path): sha(meta_path), str(array_path): sha(array_path)})
        with np.load(array_path) as data:
            cols = [meta["candidate_names"].index(name) for name in BANK]
            errors, calls = data["rmse8"][:, cols], data["calls"][:, cols]
        assert errors.shape == (len(meta["states"]), 3) and np.isfinite(errors).all()
        assert np.array_equal(calls, np.tile([124, 138, 165], (len(errors), 1)))
        split_names = np.asarray([s["split"] for s in meta["states"]])
        for split in sorted(set(split_names)):
            indices = np.flatnonzero(split_names == split)
            e = errors[indices]
            adjacent = []
            for low, high in ((0, 1), (1, 2), (0, 2)):
                gain = e[:, low] - e[:, high]
                worse = gain < 0
                positive = np.sort(gain[gain > 0])[::-1]
                adjacent.append(dict(low=BANK[low], high=BANK[high],
                    improved_states=int((gain > 0).sum()), worsened_states=int(worse.sum()),
                    unchanged_states=int((gain == 0).sum()), mean_gain=float(gain.mean()),
                    max_harm=float(max(0., -gain.min())),
                    mean_harm_when_worse=float(-gain[worse].mean()) if worse.any() else 0.,
                    top_two_share_of_positive_gain=float(positive[:2].sum()/positive.sum()) if len(positive) else 0.))
            tasks = {}
            for task in sorted({meta["states"][i]["task_name"] for i in indices}):
                local = [j for j, i in enumerate(indices) if meta["states"][i]["task_name"] == task]
                tasks[task] = dict(n=len(local), rmse8_mean=e[local].mean(0).tolist(),
                                   higher165_worse_than138=int((e[local, 2] > e[local, 1]).sum()))
            summaries[split] = dict(n=len(e), rmse8_mean=e.mean(0).tolist(), comparisons=adjacent,
                cheapest_argmin_counts=np.bincount(e.argmin(1), minlength=3).tolist(),
                nonmonotone_adjacent_states=int((np.diff(e, axis=1) > 0).any(1).sum()), tasks=tasks)
        for state, e in zip(meta["states"], errors):
            rows.append(dict(state_id=state["state_id"], split=state["split"],
                task_name=state["task_name"], episode_index=state["episode_index"],
                frame_index=state["frame_index"], rmse124=e[0], rmse138=e[1], rmse165=e[2],
                gain124to138=e[0]-e[1], gain138to165=e[1]-e[2], best_calls=[124, 138, 165][int(e.argmin())]))
    result = dict(schema_version=1, status="completed_cpu_posthoc", bank=BANK,
                  uses_exposed_test_labels=True, new_gpu_evaluation=False, retrained=False,
                  conclusions_scope="Non-nested masks and non-monotone errors coexist; no causal attribution between them.",
                  changes=changes, splits=summaries, source_sha256=provenance)
    (ROOT / "RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (ROOT / "per_state.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ["# 预算候选库的边际收益诊断（2026-11-05）", "",
        "已冻结的 124/138/165 调用候选并不是逐级增加刷新。切换预算档同时改变刷新位置；它是三种执行方案的选择，不能解释成只给同一条轨迹增加计算。",
        "", "本报告复用已有 96 train / 48 validation / 24 test 状态。test 已经暴露，本轮是事后诊断，没有重新训练、调参或新增 GPU 质量结果。NPZ 与原记录 SHA256、候选表 SHA256 均核验；误差指标为前 8 动作 RMSE。", "",
        "| 档位变化 | 净增加调用 | 增加刷新位置 | 删除刷新位置 |", "|---|---:|---:|---:|"]
    for c in changes:
        lines.append(f"| {arms[c['low']]['calls']} → {arms[c['high']]['calls']} | {c['additional_calls']} | {len(c['added_refreshes'])} | {len(c['removed_refreshes'])} |")
    lines += ["", "各层调用配额是非递减的，但具体刷新位置不嵌套。以下统计直接检验更贵方案的动作误差是否更低；不假定预算单调。", "",
              "| 数据 | 状态数 | 124→138 变差 | 138→165 变差 | 任一相邻升档变差 |", "|---|---:|---:|---:|---:|"]
    for split in ("train", "validation", "test"):
        s = summaries[split]
        lines.append(f"| {split} | {s['n']} | {s['comparisons'][0]['worsened_states']} | {s['comparisons'][1]['worsened_states']} | {s['nonmonotone_adjacent_states']} |")
    test = summaries["test"]
    lines += ["", f"test 的均值仍随预算改善：{test['rmse8_mean'][0]:.7f} → {test['rmse8_mean'][1]:.7f} → {test['rmse8_mean'][2]:.7f}。但 138→165 有 5/24 状态变差，最差恶化 {test['comparisons'][1]['max_harm']:.7f}；低档优于高档并非只出现在 test，train/validation 也存在。",
        "", "这说明动态预算不能只预测‘状态有多难’，而需要估计某个具体刷新方案相对另一个方案的收益。现有 ridge 已经预测方案收益，因此上述结果解释任务难度门控为何不足，并不证明更换标签就能修复现有预测器。",
        "", "候选不嵌套与误差非单调同时存在，尚不能判定前者导致后者；即便嵌套，非线性迭代中的误差抵消也可能令增算变差。旧 cache_cliff_20261029_v1 已做过普通相似度的嵌套删减，其 138 调用误差明显差于原 ACS，故不把‘改成嵌套’当作现成修复。",
        "", "下一步不扩展预算预测器：先结合 budget_order_mechanism_20261105_v1 对相同状态的被迫降档、预测收益和实际收益做归因；同时推进 world_action_refresh_20261105_v1 的真正省计算探针，检验世界读取与动作更新是否应使用不同刷新频率。若需要后续候选库消融，可围绕当前 weighted138 保留关键锚点，构建同逐层配额的嵌套对照，在 development 上检验；它仍只是机制实验，不能假定有效。",
        "", "结果不包含 SR、实际部署加速或新任务泛化结论。详细每状态数据见 per_state.csv，完整数字与来源指纹见 RESULTS.json。", ""]
    (ROOT / "REPORT_ZH.md").write_text("\n".join(lines))
    print(json.dumps({"changes": [{"delta": c["additional_calls"], "add": len(c["added_refreshes"]), "remove": len(c["removed_refreshes"])} for c in changes], "test": test}, ensure_ascii=False))


if __name__ == "__main__":
    main()
