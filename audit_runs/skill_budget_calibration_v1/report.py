"""Maintain a readable record of fitted budgets, masks, and paired closed-loop results."""
import datetime
import json
from pathlib import Path
import sys
import time

from schedule_bank import schedules


ROOT = Path(__file__).resolve().parent
NAMES = {"grasp_lift_proxy":"抓取起提", "transport_proxy":"搬运", "handover_proxy":"双手交接",
         "release_proxy":"释放", "unknown":"未识别"}


def read(name):
    path = ROOT / name
    return json.loads(path.read_text()) if path.exists() else {}


def report():
    coverage = read("DEMO_COHORT.json")["coverage"]["calibration"]
    policy = read("POLICY.json").get("by_skill", {})
    validation = read("VALIDATION.json")
    closed = read("CLOSED_LOOP.json")
    counts = {s:len(list((ROOT/"predictions"/s).glob("ep*_f*.npz"))) for s in ("calibration","validation")}
    mapping = schedules()
    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    lines = ["# FastWAM 技能预算与执行表", "", f"更新于 {stamp}。GPU 四档对照已保存 "
             f"{counts['calibration']}/1200 个标定状态、{counts['validation']}/900 个验证状态。",
             "", "技能由当前和历史本体状态估计。标定时平均预算上限为 68。每次规划按技能查预算，再按预算查共享执行表。",
             "", "| 技能区间 | 标定状态 | 示范条数 | 任务数 | 预算 |",
             "|---|---:|---:|---:|---:|"]
    for skill, label in NAMES.items():
        c = coverage[skill]
        value = policy.get(skill, "68（预设回退）" if skill=="unknown" or c["tasks"]<2 or c["episodes"]<12 else "待标定")
        lines.append(f"| {label} | {c['states']} | {c['episodes']} | {c['tasks']} | {value} |")
    lines.extend(["", "| 预算 | 第 1 至 10 个去噪步各刷新多少层 |", "|---:|---|"])
    for b in (60,68,97,150):
        lines.append(f"| {b} | "+", ".join(map(str,mapping[b]["calls_per_step"]))+" |")
    if (ROOT/"EXECUTION_TABLES.json").is_file():
        lines.extend(["", "每一层的布尔执行表与技能映射见 [EXECUTION_TABLES.json](EXECUTION_TABLES.json)。"])
    if validation:
        lines.extend(["", "## 独立示范验证", "", "| 策略 | 平均刷新数 | 相对全量动作的综合误差 |",
                      "|---|---:|---:|"])
        for k,v in validation["strategies"].items():
            lines.append(f"| {k} | {v['mean_budget']:.2f} | {v['loss']:.4f} |")
    if closed.get("equivalent_to_fixed68"):
        lines.extend(["", f"选出的技能预算全部为 68，可复用固定 68 的 {closed['baseline_success']}/500 成功结果。"])
        done = True
    elif closed:
        lines.extend(["", "## 500 场景配对闭环", "", "| 策略 | 已完成 | 成功 | 同场景固定 68 成功 | 救回／退化 | 平均预算 | 模型＋选择器 ms/plan |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for key, label in (("skill","技能选档"),("random","随机窗口")):
            v = closed[key]
            if v.get("plans",0):
                lines.append(f"| {label} | {v['scored']} | {v['success']} | {v['fixed68_success']} | "
                             f"{v['gains']}／{v['losses']} | {v['layer_calls']/v['plans']:.2f} | "
                             f"{v['model_selector_ms']/v['plans']:.2f} |")
        done = all(closed[k].get("scored",0)==500 for k in ("skill","random"))
    else:
        done = False
    tmp = ROOT/"SKILL_TABLE_ZH.tmp"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(ROOT/"SKILL_TABLE_ZH.md")
    return done


if __name__ == "__main__":
    while not report() and "--watch" in sys.argv:
        time.sleep(60)
