"""只读核对冻结 mask 与接口源码；仅写本实验目录，不导入 torch。"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
SOURCE = ROOT.parent / "dynamic_budget_value_20261103_v1/SCHEDULES.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(low, high):
    a = [value for row in low["mask"] for value in row]
    b = [value for row in high["mask"] for value in row]
    first = next(index for index, pair in enumerate(zip(a, b)) if pair[0] != pair[1])
    added = [list(divmod(index, 30)) for index, (x, y) in enumerate(zip(a, b)) if x and not y]
    removed = [list(divmod(index, 30)) for index, (x, y) in enumerate(zip(a, b)) if not x and y]
    return dict(low=low["name"], high=high["name"],
                first_difference_zero_based=list(divmod(first, 30)),
                identical_leading_positions=first,
                identical_leading_fresh_calls=sum(not x for x in a[:first]),
                added_fresh_positions=added, removed_fresh_positions=removed,
                added_count=len(added), removed_count=len(removed),
                fresh_positions_nested=not removed)


def main():
    source = json.loads(SOURCE.read_text())
    arms = {row["name"]: row for row in source["arms"]}
    expected = {"exchange1": 138, "global50": 165,
                "qfixed_weighted_b124": 124, "qfixed_weighted_b138": 138,
                "g50_qfixed_weighted_b165": 165}
    checked = []
    for name, calls in expected.items():
        arm = arms[name]
        mask = arm["mask"]
        assert len(mask) == 10 and all(len(row) == 30 for row in mask)
        assert all(type(value) is bool for row in mask for value in row)
        flat = [value for row in mask for value in row]
        assert flat[:33] == [False] * 33
        assert not any(mask[-1]), "末步全刷新约束变化"
        assert sum(not value for value in flat) == arm["calls"] == calls
        assert arm["cache_dtype"] == "bfloat16"
        assert hashlib.sha256(bytes(flat)).hexdigest() == arm["mask_sha256"]
        assert [sum(not value for value in row) for row in mask] == arm["calls_per_step"]
        checked.append(dict(name=name, calls=calls, suffix_calls=calls - 33,
                            mask_sha256=arm["mask_sha256"],
                            calls_per_step=arm["calls_per_step"]))
    comparisons = [compare(arms[lo], arms[hi]) for lo, hi in (
        ("exchange1", "global50"),
        ("qfixed_weighted_b124", "qfixed_weighted_b138"),
        ("qfixed_weighted_b138", "g50_qfixed_weighted_b165"))]
    for row, counts in zip(comparisons, ((58, 31), (29, 15), (51, 24))):
        assert row["first_difference_zero_based"] == [2, 23]
        assert row["identical_leading_positions"] == 83
        assert row["identical_leading_fresh_calls"] == 33
        assert (row["added_count"], row["removed_count"]) == counts
        assert not row["fresh_positions_nested"]
    original = ROOT.parent / "acs_allocation_20261101_v1/SCHEDULES.json"
    old_arms = {row["name"]: row for row in json.loads(original.read_text())["arms"]}
    for name in ("global50", "exchange1"):
        assert old_arms[name]["mask"] == arms[name]["mask"]
    world_model = ROOT.parent / "world_action_model_20261107_v1/SCHEDULES.json"
    for row in json.loads(world_model.read_text())["arms"]:
        assert row["mask"] == arms[row["name"]]["mask"]
    files = [SOURCE, original, world_model,
             ROOT.parent / "dynamic_budget_value_20261103_v1/runtime_features.py",
             ROOT.parent / "global_dynamic_cache_20261025_v1/online_runtime.py",
             ROOT.parent / "action_residual_acs_20261019_v1/runtime.py",
             ROOT.parent / "action_residual_acs_20261019_v1/legacy_runtime.py",
             ROOT.parent / "weighted138_sr_20261104_v1/sr_adapter.py",
             ROOT.parent / "weighted138_sr_20261104_v1/robotwin_root/script/eval_policy.py",
             ROOT.parent / "next_wam_20261022_v1/fastwam_source/experiments/robotwin/fastwam_policy/deploy_policy.py"]
    report = dict(status="PASS", scope="CPU 标准库静态检查；未执行模型、模拟器、CUDA Graph 或 GPU。",
                  mask_true_means="复用缓存残差；False 表示 fresh block",
                  prefix=dict(fresh_calls=33, positions="step0 的 layer0..29 + step1 的 layer0..2；索引从0开始"),
                  arms=checked, comparisons=comparisons,
                  original_and_world_model_masks_identical=True,
                  source_sha256={str(path.relative_to(REPO)): sha(path) for path in files},
                  unverified=["实际 GPU 数值一致性", "新动态策略闭环 SR", "新信号和分图部署延迟", "新增 episode 状态接口；尚未实现"])
    target = ROOT / "RUNTIME_CHECK.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status=report["status"], arms=len(checked), comparisons=len(comparisons),
                          report=str(target), gpu_used=False), ensure_ascii=False))


if __name__ == "__main__":
    main()
