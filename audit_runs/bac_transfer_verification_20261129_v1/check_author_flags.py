"""Replay the pinned authors' ACS, BUA loader and actual inference flags on the 50 banks."""
import ast
import hashlib
import json
import logging
from pathlib import Path
import pickle
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parent
CAL = ROOT.parent / "full_bac50_sr_20261125_v1"
UPSTREAM = ROOT.parent / "full_bac_20261021_v1/official_reference/BACInfer"
BLOBS = {"analysis/optimal_cache_scheduler.py": "938eb86175977fcb62a9a4c9fed7121160c00540",
         "analysis/bu_block_selection.py": "381cd3ffd78e4e56b014f40a7a3b1def2d5ba1b9",
         "core/diffusion_cache_wrapper.py": "30245f1f162e1454125a91d3f60c6f4813769aee"}


def upstream_function(path, name, cls=None):
    # Load the actual function bodies without installing the unrelated DP-T policy model.
    data = (UPSTREAM / path).read_bytes()
    assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == BLOBS[path]
    nodes = ast.parse(data).body
    if cls:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls).body
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {**globals(), "logger": logging.getLogger("upstream_replay")}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(UPSTREAM / path), "exec"), scope)
    return scope[name]


def summarize():
    solve = upstream_function("analysis/optimal_cache_scheduler.py", "compute_optimal_steps", "OptimalCacheScheduler")
    select = upstream_function("analysis/bu_block_selection.py", "select_top_error_blocks")
    loader = upstream_function("core/diffusion_cache_wrapper.py", "_load_block_optimal_steps", "FastDiffusionPolicy")
    flags = upstream_function("core/diffusion_cache_wrapper.py", "_update_cache_flags", "FastDiffusionPolicy")
    schedules = json.loads((CAL / "SCHEDULES.json").read_text())["by_task"]
    quotas = json.loads((CAL / "CALIBRATION_PROTOCOL.json").read_text())["updates_per_layer"]
    layers = [(f"decoder.layers.{l}", None) for l in range(30)]
    keys = [f"{layer}_{kind}" for layer, _ in layers for kind in ("sa_block", "mha_block", "ff_block")]
    out = {}
    with TemporaryDirectory() as temp:
        base = Path(temp)
        # The author's loader takes one quota in its filename convention; matching
        # against our 3/4-quota adaptation requires passing the actual DP lists.
        files = []
        for layer, _ in layers:
            for branch in range(1, 4):
                name = f"{layer}.dropout{branch}"
                (base / name).mkdir()
                files.append(base / name / f"optimal_steps_{name}_3_cosine.pkl")
        for task, record in sorted(schedules.items()):
            with np.load(CAL / "calibration/tasks" / task / "STATISTICS.npz") as arrays:
                sim, l1 = arrays["cosine"], arrays["l1"]
            raw = ~np.asarray(record["raw_mask"])
            bua = ~np.asarray(record["mask"])
            for b, file in enumerate(files):
                steps = solve(SimpleNamespace(similarity_matrix=sim[b], metric="cosine"), quotas[b // 3])
                assert steps == np.flatnonzero(raw[:, b]).tolist()
                file.write_bytes(pickle.dumps(steps))
            selected = [k for k, _ in select(dict(zip(keys, l1)), 5)]
            assert set(selected) == {keys[b] for b in record["selected_blocks"]}
            cache = {"num_bu_blocks": 5, "bu_blocks": selected, "mode": "optimal"}
            loader(cache, layers, str(base), 3, "cosine")
            for b, k in enumerate(keys):
                assert cache["block_steps"][k] == np.flatnonzero(bua[:, b]).tolist()
            for t in range(10):
                flags(cache, t)
                assert [cache["should_cache"][k] for k in keys] == bua[t].tolist()
            flags(cache, 99)
            assert all(cache["should_cache"].values())
            terminal = bua.copy()
            terminal[-1] = True
            control = bua.copy()
            missing = ~bua[-1]
            assert not bua[1, missing].any()
            control[1, missing] = True
            assert np.array_equal(terminal.sum(0), control.sum(0))
            out[task] = {"pre_bua_calls": int(raw.sum()), "existing_calls": int(bua.sum()),
                         "existing_terminal": int(bua[-1].sum()), "extra_at_terminal": int(missing.sum()),
                         "terminal_or_step2_control_calls": int(terminal.sum())}
    assert len(out) == 50
    return {"upstream_commit": "82029a6fb0573fd07f4b26088219b0eb5ccc5a67", "git_blobs": BLOBS,
            "author_dp_branches_matched": 50 * 90, "author_bua_tasks_matched": 50,
            "literal_10step_flags_checked": 50 * 90 * 10, "literal_step99_forced_branches": 50 * 90,
            "terminal_index_for_10step_adaptation": 9, "by_task": out}


if __name__ == "__main__":
    result = summarize()
    (ROOT / "author_flag_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    rows = list(result["by_task"].values())
    for field in rows[0]:
        values = [r[field] for r in rows]
        print(field, min(values), float(np.mean(values)), max(values))
