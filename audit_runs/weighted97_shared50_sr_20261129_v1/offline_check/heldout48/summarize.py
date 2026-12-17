"""Recompute paired metrics from the three full action arrays for each frozen input."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parents[2]


def rmse(a, b):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def sign_counts(deltas):
    return dict(better=sum(d < 0 for d in deltas), tied=sum(d == 0 for d in deltas),
                worse=sum(d > 0 for d in deltas))


def main():
    result = json.loads((ROOT / "RESULTS.json").read_text())
    cohort = json.loads((ROOT / "COHORT.json").read_text())
    original_protocol = AUDITS / "bac_transfer_verification_20261129_v1/causal/PROTOCOL.json"
    assert cohort == json.loads(original_protocol.read_text())["states"]
    assert result["scheduled"] == result["completed"] == len(cohort) == 48
    tasks = Counter(r["task"] for r in cohort)
    assert len(tasks) == 16 and set(tasks.values()) == {3}
    episodes = defaultdict(list)
    for spec, row in zip(cohort, result["states"]):
        assert all(row[k] == v for k, v in spec.items())
        with np.load(ROOT / row["array_file"]) as arrays:
            assert all(arrays[k].shape == (32,14) for k in ("full300", "plain97", "weighted97"))
            metrics = {}
            for k in ("plain97", "weighted97"):
                for name, end in (("prefix8_rmse", 8), ("all32_rmse", 32)):
                    value = rmse(arrays[k][:end], arrays["full300"][:end])
                    assert np.isclose(value, row[k][name], rtol=0, atol=1e-14)
                    metrics[k, name] = value
        episodes[row["task"], row["episode_index"]].append(metrics)
    all_rows = [r for episode in episodes.values() for r in episode]
    means = {}
    for metric in ("prefix8_rmse", "all32_rmse"):
        episode_rows = []
        delta = [r["weighted97", metric] - r["plain97", metric] for r in all_rows]
        for (task, eid), rows in episodes.items():
            p, w = [float(np.mean([r[arm, metric] for r in rows])) for arm in ("plain97", "weighted97")]
            episode_rows.append(dict(task=task, episode=eid, states=len(rows), plain97=p, weighted97=w, delta=w-p))
        p, w = [float(np.mean([r[arm,metric] for r in all_rows])) for arm in ("plain97","weighted97")]
        ep_delta = np.array([r["delta"] for r in episode_rows])
        omit_one = (ep_delta.sum() - ep_delta) / (len(ep_delta) - 1)
        means[metric] = dict(state_mean_plain=p, state_mean_weighted=w, delta_mean=w-p,
                             relative_percent=100*(w/p-1), state_directions=sign_counts(delta),
                             state_median_delta=float(np.median(delta)),
                             episode_median_delta=float(np.median(ep_delta)),
                             leave_one_episode_out_mean_delta_range=[float(omit_one.min()),float(omit_one.max())],
                             episode_mean_plain=float(np.mean([r["plain97"] for r in episode_rows])),
                             episode_mean_weighted=float(np.mean([r["weighted97"] for r in episode_rows])),
                             episode_directions=sign_counts([r["delta"] for r in episode_rows]), by_episode=episode_rows)
    pilot = json.loads((ROOT.parent/"COHORT.json").read_text())
    overlap = sorted({r["observation_sha256"] for r in cohort} & {r["observation_sha256"] for r in pilot})
    for checksum in overlap:
        row = next(r for r in result["states"] if r["observation_sha256"] == checksum)
        with np.load(ROOT/row["array_file"]) as a, np.load(ROOT.parent/row["array_file"]) as b:
            assert all(np.array_equal(a[k], b[k]) for k in a.files)
    report = dict(input_protocol_sha256=hashlib.sha256(original_protocol.read_bytes()).hexdigest(),
                  states=48, episodes=16, pilot_overlapping_inputs=overlap, **means)
    (ROOT/"SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n")
    s = means["prefix8_rmse"]
    s32 = means["all32_rmse"]
    lines = ["# 加权共享 97 与普通共享 97 的 48 个真实验证状态", "",
             f"前 8 个动作平均 RMSE 为普通 97 **{s['state_mean_plain']:.7f}**、加权 97 **{s['state_mean_weighted']:.7f}**。"
             f"以普通 97 为基准，变化 {s['relative_percent']:+.2f}%。",
             f"逐状态有 {s['state_directions']['better']} 个误差降低、{s['state_directions']['worse']} 个升高、{s['state_directions']['tied']} 个相同。"
             f"先在同一轨迹的三帧取均值，再逐轨迹比对，{s['episode_directions']['better']} 条改善、{s['episode_directions']['worse']} 条变差、{s['episode_directions']['tied']} 条相同。",
             f"16 条轨迹每条各有 3 帧，因此逐轨迹宏平均与状态平均相同。加权减普通的轨迹均值差中位数为 {s['episode_median_delta']:+.7f}。"
             f"每次去掉一条轨迹重算，其余 15 条平均差范围为 [{s['leave_one_episode_out_mean_delta_range'][0]:+.7f}, {s['leave_one_episode_out_mean_delta_range'][1]:+.7f}]。"
             f"全 32 动作 RMSE 两组分别为 {s32['state_mean_plain']:.7f} 与 {s32['state_mean_weighted']:.7f}。",
             "", "| Task | Episode | 普通 97 前8 RMSE | 加权 97 前8 RMSE | 加权 − 普通 |",
             "|---|---:|---:|---:|---:|"]
    for r in s["by_episode"]:
        lines.append(f"| {r['task']} | {r['episode']} | {r['plain97']:.7f} | {r['weighted97']:.7f} | {r['delta']:+.7f} |")
    lines += ["", "固定输入来自 BAC 诊断预先选定的 16 个任务，每任务取一条独立于标定集的验证轨迹及其三帧。"
              "逐文件 SHA-256 核验真实三相机拼图、指令、本体和保存的固定动作噪声。"
              "CPU BF16 eager 的原生 FastWAM 视觉专家、文本编码器、VAE 从同一观测生成条件，三个动作循环共享同一份条件和初始噪声。"
              "误差是各组归一化动作相对同输入原版动作的差，不衡量 SR 或 GPU 速度。"
              "先导组重叠的 3 帧单独重算，三个方法的动作均逐位匹配，两组结果须分别报告。",
              "", "[逐状态 RMSE 与对应动作数组](RESULTS.json) · [逐轨迹汇总](SUMMARY.json) · [冻结输入](COHORT.json) · [重放实现](../paired_real_inputs.py)"]
    (ROOT/"REPORT_ZH.md").write_text("\n".join(lines) + "\n")
    print({k:v for k,v in s.items() if k != "by_episode"})


if __name__ == "__main__":
    main()
