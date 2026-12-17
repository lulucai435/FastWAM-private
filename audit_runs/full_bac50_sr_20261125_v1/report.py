"""Compare the four actual policies on identical, admitted RoboTwin scenes."""

from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
ACS = ROOT.parent / "task_terminal97_all50_20261125_v1/closed_loop"
NATIVE = ROOT / "closed_loop"
ARMS = {"full300": "FastWAM 原版", "bac75": "完整 BAC75 · 每任务一张表",
        "task97": "ACS97 · 每任务一张表", "shared50": "ACS97 · 50 任务共享"}
NEW_ARMS = {"full300", "bac75"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_text(path, content):
    with NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        tmp.write(content)
    os.replace(tmp.name, path)


def collect(tasks):
    scenes = defaultdict(dict)
    for directory, arms in ((ACS, set(ARMS) - NEW_ARMS), (NATIVE, NEW_ARMS)):
        receipts = sorted((directory/"runs").glob("*/search/episodes/[0-9][0-9][0-9][0-9].json"))
        if not receipts:
            continue
        manifest_sha = digest(directory/"MANIFEST.json")
        for path in receipts:
            r = read(path)
            task, n, arm = r["task"], r["canonical_scene_id"], r["case"]["arm"]
            assert r["manifest_sha256"] == manifest_sha and task in tasks and n in (0, 1)
            assert arm in arms and arm not in scenes[task, n]
            assert type(r["success"]) is bool and r["replans"] > 0
            pair = ACS/"pairs"/task/f"{n:04d}.json"
            original = read(pair)
            assert r["scene_seed"] == original["scene_seed"] and r["pair_sha256"] == digest(pair)
            fresh = r["total_refreshed_submodules"] if arm in NEW_ARMS else 3 * r["total_layer_calls"]
            scenes[task, n][arm] = dict(success=r["success"], plans=r["replans"],
                refreshed_branches=fresh, planning_ms=r["total_selection_and_model_ms"])
    return scenes


def report():
    with (ROOT/"jobs"/"report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return render_report()


def render_report():
    design = read(ACS/"PROTOCOL.json")
    tasks = design["tasks"]
    scenes = collect(tasks)
    counts = Counter(arm for result in scenes.values() for arm in result)
    def success_rate(rows, arm):
        if not rows:
            return "—"
        n = sum(row[arm]["success"] for row in rows)
        return f"{n}/{len(rows)}（{n / len(rows):.1%}）"

    paired = {key: value for key, value in scenes.items() if set(value) == set(ARMS)}
    cached_arms = ("bac75", "task97", "shared50")
    common_cached = {key: row for key, row in scenes.items() if all(a in row for a in cached_arms)}
    marks = [f"# 完整 BAC 与 ACS97 在 50 个任务上的闭环对照", "",
             f"四组均已完成 {len(paired)}/100 个配对场景。每个任务预设两个场景。",
             f"三种缓存方法共有 {len(common_cached)} 个已完成的相同场景，覆盖 {len({t for t, _ in common_cached})} 个任务。成功率按场景计，每条完成的轨迹计一次。", "",
             "| 方法 | 已跑轨迹 | 已完成场景成功率 | 三种缓存方法共同场景成功率 | 四组共同场景成功率 | 四组配对每 plan 重算子模块数 | 四组配对每 plan 推理时间（ms） |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, name in ARMS.items():
        rows = [v[arm] for v in paired.values()]
        plans = sum(r["plans"] for r in rows)
        raw_sr = success_rate([v for v in scenes.values() if arm in v], arm)
        cached_sr = success_rate(common_cached.values(), arm) if arm in cached_arms else "—"
        sr = success_rate(paired.values(), arm)
        calls = f'{sum(r["refreshed_branches"] for r in rows)/plans:.2f}' if plans else "—"
        timing = f'{sum(r["planning_ms"] for r in rows)/plans:.2f}' if plans else "—"
        marks.append(f"| {name} | {counts[arm]}/100 | {raw_sr} | {cached_sr} | {sr} | {calls} | {timing} |")
    marks.extend(["", "每层包含联合注意力、上下文交叉注意力和 FFN 三个子模块。原版每个 plan 更新 900 个子模块，整层 ACS97 对应 291 次子模块更新。完整 BAC 的实际更新数包含 BUA 追加的刷新，随任务而变。子模块的运算成本不同。",
                  "", "原版走发布模型的原生 eager 推理，三种缓存方法使用优化后的执行后端。BAC 在 SCO 上运行，另外三组在本地运行。计时排除图预热，跨组耗时比较还包含运行环境和执行后端的差异。", "",
                  "| 配对对比 | 场景数 | 仅完整 BAC 成功 | 仅对照成功 |", "|---|---:|---:|---:|"])
    for arm in ("task97", "shared50", "full300"):
        both = [v for v in scenes.values() if "bac75" in v and arm in v]
        a = sum(v["bac75"]["success"] and not v[arm]["success"] for v in both)
        b = sum(v[arm]["success"] and not v["bac75"]["success"] for v in both)
        marks.append(f"| 完整 BAC 与 {ARMS[arm]} | {len(both)} | {a} | {b} |")
    replace_text(ROOT/"REPORT_ZH.md", "\n".join(marks)+"\n")
    return dict(completed={a:counts[a] for a in ARMS}, paired=len(paired))


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False))
