"""Descriptive development-set analysis after outcome-hidden annotations finish.

No fitting, threshold search, causal-stage claim, or GPU inference.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANNOTATIONS = ROOT / "annotation_pack/pilot_annotation/ANNOTATIONS.jsonl"
INDEX = ROOT / "annotation_pack/private_review/SOURCE_INDEX.json"
OUT = ROOT / "results"
OUTCOMES = ("rescue", "harm", "both_fail", "both_succeed")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    c = Counter(r["outcome"] for r in rows)
    assert set(c) <= set(OUTCOMES)
    return {
        "paired_points": len(rows),
        "initial_scenes": len({(r["task"], r["scene"]) for r in rows}),
        **{k: c[k] for k in OUTCOMES},
        "net_rescue_points": c["rescue"] - c["harm"],
        "confidence_counts": dict(Counter(str(r.get("confidence")) for r in rows)),
    }


def grouped(rows, field):
    groups = defaultdict(list)
    for r in rows:
        v = r.get(field) or "unknown"
        assert isinstance(v, str), (r["case_id"], field, v)
        groups[v].append(r)
    return {k: summarize(v) for k, v in sorted(groups.items())}


def table(groups):
    lines = ["| 分组 | 点数 | 初始场景数 | 救回 | 伤害 | 双失败 | 双成功 | 救回减伤害 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, s in groups.items():
        vals = [s[k] for k in ("paired_points", "initial_scenes", *OUTCOMES, "net_rescue_points")]
        lines.append("| " + str(label) + " | " + " | ".join(map(str, vals)) + " |")
    return "\n".join(lines)


def main():
    # Capture the annotation digest before opening the separate result mapping.
    annotation_digest = sha(ANNOTATIONS)
    annotations = [json.loads(x) for x in ANNOTATIONS.read_text().splitlines() if x.strip()]
    assert len(annotations) == len({x["case_id"] for x in annotations}) == 42
    source = json.loads(INDEX.read_text())
    mapping = {r["case_id"]: r for r in source["cases"]}
    assert set(mapping) == {r["case_id"] for r in annotations}
    cases_path = ROOT.parent / "action_quality_gate_20261115_v1/CASES.json"
    original = json.loads(cases_path.read_text())["rows"]
    assert {r["state_id"] for r in original} == {r["state_id"] for r in mapping.values()}
    # The endpoint comparison must not include another later budget upgrade.
    for case in original:
        for arm in ("low", "high"):
            episode_path = Path(case[arm]["episode_path"])
            assert sha(episode_path) == case[arm]["episode_sha256"]
            episode = json.loads(episode_path.read_text())
            assert all(int(p["budget"]) == 97 for p in episode["plans"]
                       if p["planning_index"] > case["index"])
    joined = []
    for label in annotations:
        meta = mapping[label["case_id"]]
        joined.append({**label, **{k: meta[k] for k in (
            "state_id", "task", "scene", "plan_index0", "first_plan", "prefix_has_high", "outcome")}})
    strata = {
        "all": joined,
        "first_plan": [r for r in joined if r["first_plan"]],
        "history_all": [r for r in joined if not r["first_plan"]],
        "history_all97": [r for r in joined if not r["first_plan"] and not r["prefix_has_high"]],
        "history_contains165": [r for r in joined if not r["first_plan"] and r["prefix_has_high"]],
    }
    report = {
        "scope": "Development-set visual annotations; no new rollout or generalization claim",
        "annotation_sha256": annotation_digest,
        "mapping_sha256": sha(INDEX),
        "paired_cases_sha256": sha(cases_path),
        "all_pairs_continue_with97_after_current_plan": True,
        "script_sha256": sha(Path(__file__)),
        "strata": {key: {"total": summarize(rows), "by_skill": grouped(rows, "skill"),
                         "by_phase": grouped(rows, "phase")} for key, rows in strata.items()},
        "rows": joined,
    }
    assert sha(ANNOTATIONS) == annotation_digest
    OUT.mkdir(exist_ok=True)
    (OUT / "ANNOTATED_RESULTS.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    columns = ["case_id", "task", "scene", "plan_index0", "first_plan", "prefix_has_high",
               "outcome", "skill", "phase", "confidence", "holding_observed",
               "support_observed", "evidence"]
    with (OUT / "ANNOTATED_RESULTS.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(joined)
    lines = ["# 42 个已有状态的技能/阶段试标与结果对照", "",
             "只对已有轨迹做图像分析，没有新增 GPU 推理或 SR 实验。标注者使用匿名当前/历史图像，"
             "没有获得结果映射；标注完成后才由此脚本关联结果。图像试标不是人工核验真值。", "",
             "数据经过成败筛选和窗口搜索，且同一初始场景多次出现。以下数字是开发点描述，"
             "不是阶段对总体 SR 的因果效应或独立测试准确率；本轮没有训练/挑选预算策略。", "",
             f"标注 SHA256：`{annotation_digest}`。未知阶段保留，不用最终结果改写。", "",
             "## 按历史条件分层", "",
             table({k: v["total"] for k, v in report["strata"].items()}), "",
             "`first_plan` 与 `history_all` 相加为全部数据；后两个 history 分组进一步拆分 `history_all`，不可重复相加。", ""]
    for key in ("all", "history_all97", "history_contains165", "first_plan"):
        s = report["strata"][key]
        lines.extend([f"## {key}：技能", "", table(s["by_skill"]), "",
                      f"## {key}：内部阶段", "", table(s["by_phase"]), ""])
    lines.extend(["## 解释范围", "",
                  "技能由当前证据推断，接触、牢固持物与支撑状态可能因遮挡而不可确认。"
                  "相同技能中的阶段差别，以及同一阶段中的几何状态差别，仍需逐点检查。", "",
                  "不能根据该表直接制定‘出现某技能就升到165’的线上规则；尤其不能用首plan的5个救回替代后续动态预算证据。"
                  "下一步应优先核验有不同结果的同阶段状态，再按预先固定条件做新场景预算干预。", ""])
    (OUT / "PILOT_RESULTS_ZH.md").write_text("\n".join(lines))
    print(json.dumps({k: {"total": v["total"], "by_phase": v["by_phase"]}
                      for k, v in report["strata"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
