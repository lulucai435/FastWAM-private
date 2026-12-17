"""Write a paired progress report for the gripper and fixed60 recovery runs."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
FIXED60 = ROOT.parent / "fixed60_all50_20261203_v1"
DYNAMIC = ("edge", "anticipate", "random")
LABELS = {
    "fixed68": "固定 68",
    "edge": "夹爪开关触发",
    "anticipate": "提前预测开关",
    "random": "随机窗口",
    "fixed60": "固定 60",
}


def load_record(path, arm, pair):
    ep = json.loads(path.read_text())
    assert ep["arm"] == arm and ep["pair_sha256"] == pair
    assert type(ep["success"]) is bool
    plans = ep["replans"]
    assert plans > 0
    if "plans" in ep:
        assert plans == len(ep["plans"])
    high = sum(plan["budget"] == 150 for plan in ep["plans"]) if arm in DYNAMIC else 0
    calls = ep["total_layer_calls"]
    assert calls == plans * (60 if arm == "fixed60" else 68) + 82 * high
    ms = ep["total_selection_and_model_ms"] if "plans" in ep else ep["selection_and_model_ms"]
    return ep["success"], plans, high, calls, ms


def write_report(baselines, records):
    keys = set(baselines)
    present = {}
    for arm in (*DYNAMIC, "fixed60"):
        root = FIXED60 if arm == "fixed60" else ROOT
        present[arm] = set()
        for path in (root / "runs" / arm).glob("*/episodes/[0-9][0-9][0-9][0-9].json"):
            key = path.parents[1].name, int(path.stem)
            if key not in records[arm]:
                records[arm][key] = load_record(path, arm, baselines[key]["pair_sha256"])
            present[arm].add(key)
    common = keys.intersection(*(present[arm] for arm in DYNAMIC))
    lines = [
        "# FastWAM 续跑配对结果", "",
        f"更新时间 {datetime.now().astimezone().isoformat(timespec='seconds')}。每组目标 500 条。",
        "", "| 策略 | 已完成 | 待补 |", "|---|---:|---:|",
    ]
    for arm, done in present.items():
        lines.append(f"| {LABELS[arm]} | {len(done)} | {len(keys - done)} |")
    for title, arms, subset in [
        ("动态预算，共同完成的场景", ("fixed68", *DYNAMIC), common),
        ("首末步全刷消融，已配对的场景", ("fixed68", "fixed60"), present["fixed60"]),
    ]:
        lines.extend(["", f"## {title}", "",
                      "| 策略 | 成功数 | 成功率 | 救回／退化（对固定 68） | 高档 plan 占比 | 平均预算 | 模型＋选择器 ms/plan |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        if not subset:
            continue
        for arm in arms:
            rows = records[arm]
            success, plans, high, calls, ms = map(sum, zip(*(rows[k] for k in subset)))
            gains = sum(rows[k][0] and not baselines[k]["success"] for k in subset)
            losses = sum(baselines[k]["success"] and not rows[k][0] for k in subset)
            n = len(subset)
            lines.append(f"| {LABELS[arm]} | {success}/{n} | {success/n:.1%} | {gains}／{losses} | "
                         f"{high/plans:.1%} | {calls/plans:.2f} | {ms/plans:.2f} |")
    if common:
        random, edge = records["random"], records["edge"]
        wins = sum(random[k][0] and not edge[k][0] for k in common)
        losses = sum(edge[k][0] and not random[k][0] for k in common)
        shortfall = sum(edge[k][2] - random[k][2] for k in common)
        lines.extend(["", f"随机组相对开关触发组救回 {wins} 条、退化 {losses} 条。"
                      f"随机组实际少执行 {shortfall} 个高档 plan。"])
    target = ROOT / "PAIRED_PROGRESS_ZH.md"
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(target)
    return all(done == keys for done in present.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    baseline_rows = json.loads((ROOT / "BASELINES.json").read_text())
    baselines = {(task, r["scene"]): r for task, rows in baseline_rows.items() for r in rows}
    assert len(baselines) == 500
    records = {arm: {} for arm in LABELS}
    for key, r in baselines.items():
        value = load_record(Path(r["path"]), "fixed68", r["pair_sha256"])
        assert value[0] == r["success"]
        records["fixed68"][key] = value
    while not write_report(baselines, records) and args.watch:
        time.sleep(60)
