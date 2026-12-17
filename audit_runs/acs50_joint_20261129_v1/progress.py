"""Summarize scored native episodes only, paired by the frozen canonical scene."""
from datetime import datetime, timezone
import fcntl
import hashlib
from itertools import combinations
import json
from pathlib import Path

from worker import ARMS, BASELINES, ROOT, read, write


OUT = ROOT / "progress"
OLD_FIXED = ROOT.parent / "acs50_noprefix_10scenes_20261126_v1"
ARM_FROM_HISTORY = {"shared97": "shared50", "task97": "task97"}


def file_row(path, cache):
    stat = path.stat()
    stamp = [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    key = str(path)
    entry = cache.get(key)
    if entry and entry["stamp"] == stamp:
        return entry["row"]
    data = path.read_bytes()
    r = json.loads(data)
    new_route = path.is_relative_to(ROOT / "runs")
    plans = r["replans"]
    assert plans == len(r["plans"]) > 0 and type(r["success"]) is bool
    fallback = False
    if new_route:
        backend = r["backend"]
        fallback = r["numerical_fallback"]
        assert type(fallback) is bool and backend == ("same_mask_eager" if fallback else "compiled_graph")
        assert all(p["backend"] == backend for p in r["plans"])
    row = dict(task=r["task"], scene=r["canonical_scene_id"], seed=r["scene_seed"],
               arm=r["case"]["arm"], pair=r["pair_sha256"], success=r["success"],
               plans=plans, model_selector_ms=r["total_selection_and_model_ms"], wall_s=r["rollout_wall_s"],
               block_calls=r.get("total_layer_calls"), submodule_calls=r.get("total_refreshed_submodules"),
               mask=r["plans"][0].get("mask_sha256"), bank=r.get("schedules_sha256"), fallback=fallback,
               reused_from_earlier_run=bool(r.get("reused_from")), sha256=hashlib.sha256(data).hexdigest())
    assert (row["block_calls"] is None) != (row["submodule_calls"] is None)
    assert row["model_selector_ms"] >= 0 and row["wall_s"] >= 0
    cache[key] = dict(stamp=stamp, row=row)
    return row


def collect(cache):
    cohort = read(ROOT / "COHORT.json")["tasks"]
    expected = {(task, c["scene"]): c for task, scenes in cohort.items() for c in scenes}
    assert len(expected) == 500 and len({c["pair_sha256"] for c in expected.values()}) == 500
    starts = read(ROOT / "reuse/baseline_at_launch.json")
    bank = hashlib.sha256((ROOT / "bank/SCHEDULES.json").read_bytes()).hexdigest()
    records = {arm: {} for arm in ARMS}

    def include(row, arm, task, scene, history):
        ref = expected[task, scene]
        assert (row["task"], row["scene"], row["pair"], row["seed"]) == (task, scene, ref["pair_sha256"], ref["seed"])
        assert row["pair"] not in records[arm], (arm, task, scene, "duplicate scored episode")
        records[arm][row["pair"]] = dict(row, historical=history)

    for path in (BASELINES / "runs").glob("*/search/episodes/*.json"):
        row = file_row(path, cache)
        arm = row["arm"]
        assert arm in ("full300", "bac75")
        path_at_launch = starts[arm].get(str(path.relative_to(BASELINES)))
        assert path_at_launch is None or path_at_launch == row["sha256"]
        assert path.parent.parent.parent.name == row["task"] and int(path.stem) == 2 * row["scene"] + int(arm == "bac75")
        include(row, arm, row["task"], row["scene"], bool(path_at_launch or row["reused_from_earlier_run"]))
    for arm, old_arm in ARM_FROM_HISTORY.items():
        for p in (ROOT / "reuse" / arm).glob("*/*.json"):
            ref = read(p)
            task, scene = p.parent.name, int(p.stem)
            source = Path(ref["source"])
            assert source.is_relative_to(OLD_FIXED / "runs")
            row = file_row(source, cache)
            assert (old_arm, ref["pair_sha256"], ref["source_sha256"], ref["mask_sha256"], ref["success"]) == (
                row["arm"], row["pair"], row["sha256"], row["mask"], row["success"])
            include(row, arm, task, scene, True)
    for arm in ARMS:
        for p in (ROOT / "runs" / arm).glob("*/episodes/*.json"):
            row = file_row(p, cache)
            assert row["arm"] == arm and row["bank"] == bank
            include(row, arm, p.parent.parent.name, int(p.stem), False)
    return records


def timing(rows):
    n = len(rows)
    plans = sum(r["plans"] for r in rows)
    t = sum(r["model_selector_ms"] for r in rows)
    return dict(episodes=n, plans=plans, model_selector_ms_per_plan=t/plans if plans else None,
                model_selector_s_per_rollout=t/(1000*n) if n else None,
                rollout_wall_s_mean=sum(r["wall_s"] for r in rows)/n if n else None)


def summarize(rows):
    n = len(rows)
    success = sum(r["success"] for r in rows)
    history = sum(r["historical"] for r in rows)
    fallback = [r for r in rows if r["fallback"]]
    standard = [r for r in rows if not r["fallback"]]
    plans = sum(r["plans"] for r in rows)
    counts = {}
    for unit in ("block_calls", "submodule_calls"):
        counts[unit + "_per_plan"] = None
        if plans and all(r[unit] is not None for r in rows):
            counts[unit + "_per_plan"] = sum(r[unit] for r in rows) / plans
    return dict(completed=n, successful=success, sr=success/n if n else None, historical=history,
                newly_scored=n-history, numerical_fallback=len(fallback),
                fallback_successful=sum(r["success"] for r in fallback),
                standard_backend_timing=timing(standard), fallback_timing=timing(fallback), **counts)


def report(records):
    groups = {a: summarize(list(v.values())) for a, v in records.items()}
    shared = set.intersection(*(set(v) for v in records.values()))
    contrasts = {}
    for a, b in combinations(ARMS, 2):
        p = records[a].keys() & records[b].keys()
        wins_a = sum(records[a][k]["success"] and not records[b][k]["success"] for k in p)
        wins_b = sum(records[b][k]["success"] and not records[a][k]["success"] for k in p)
        speed = [k for k in p if not records[a][k]["fallback"] and not records[b][k]["fallback"]]
        contrasts[f"{a}__{b}"] = dict(scenes=len(p), a=a, b=b, a_only=wins_a, b_only=wins_b,
            a_success=sum(records[a][k]["success"] for k in p), b_success=sum(records[b][k]["success"] for k in p),
            sr_difference_a_minus_b=(wins_a-wins_b)/len(p) if p else None,
            matched_standard_backend_timing={arm:timing([records[arm][k] for k in speed]) for arm in (a,b)})
    all_speed = {k for k in shared if all(not row[k]["fallback"] for row in records.values())}
    return dict(as_of_utc=datetime.now(timezone.utc).isoformat(), target_per_arm=500, arms=groups,
        seven_way_paired_scenes=len(shared),
        seven_way_paired={a:summarize([v[k] for k in shared]) for a,v in records.items()},
        seven_way_common_standard_backend_timing={a:timing([v[k] for k in all_speed]) for a,v in records.items()},
        pairwise=contrasts)


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/"progress.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache_file = OUT / "receipt_cache.json"
        cache = read(cache_file) if cache_file.exists() else {}
        result = report(collect(cache))
        write(cache_file, cache)
        write(OUT / "STATUS.json", result)
    for arm, r in result["arms"].items():
        sr = "—" if r["sr"] is None else f"{r['successful']}/{r['completed']} ({r['sr']:.1%})"
        print(f"{arm:14s} {r['completed']:>3}/500  SR={sr:>16s}  "
              f"historical={r['historical']:>3}  new={r['newly_scored']:>3}  fallback={r['numerical_fallback']}")
    print("seven-way paired:", result["seven_way_paired_scenes"])


if __name__ == "__main__":
    main()
