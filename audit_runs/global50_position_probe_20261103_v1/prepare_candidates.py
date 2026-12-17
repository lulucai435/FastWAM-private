"""CPU-only, calibration-only G50 position probes; never read action/SR labels.

The choice to include integration weights is motivated by previous exploration,
not an independent method discovery. Exhaustive local search certifies only the
best single modification of the given calibration proxy. MILP certificates have
the numerical scope documented by the imported, frozen schedule solver.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
CLIFF = AUDITS / "cache_cliff_20261029_v1"
ALLOCATION = AUDITS / "acs_allocation_20261101_v1"
ALTERNATIVE = AUDITS / "alternative_directions_20261031_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate(mask, prefix_layers=3):
    assert mask.dtype == np.bool_ and mask.ndim == 2
    assert not mask[0].any() and not mask[1, :prefix_layers].any()
    assert not mask.all(axis=1).any()


def layer_score(sim, mask, weights):
    """Target-axis weights; no rounding of scores or gain-based pruning."""
    targets = np.arange(len(mask))
    anchor = np.maximum.accumulate(np.where(~mask, targets, 0))
    return float(np.sum(sim[anchor, targets] * weights, dtype=np.float64))


def mask_score(sim, mask, weights):
    return sum(layer_score(sim[l], mask[:, l], weights) for l in range(mask.shape[1]))


def enumerate_changes(sim, baseline, weights, prefix_layers=3):
    """Enumerate every valid single restore and every valid joint single swap.

    A swap is scored after BOTH changes, including when they share a layer.
    Sort by descending float64 proxy gain then ascending zero-based positions.
    No terminal constraint is imposed; retained terminal coverage is reported.
    """
    validate(baseline, prefix_layers)
    additions = [tuple(map(int, x)) for x in np.argwhere(baseline)]
    donors = [(int(t), int(l)) for t, l in np.argwhere(~baseline)
              if t != 0 and not (t == 1 and l < prefix_layers)]
    old = [layer_score(sim[l], baseline[:, l], weights)
           for l in range(baseline.shape[1])]
    fresh = (~baseline).sum(axis=1)
    restores, exchanges = [], []
    for t, l in additions:
        column = baseline[:, l].copy()
        column[t] = False
        gain = layer_score(sim[l], column, weights) - old[l]
        restores.append((-gain, t, l))
        for td, ld in donors:
            if fresh[td] == 1 and td != t:
                continue
            donor_column = column.copy() if ld == l else baseline[:, ld].copy()
            donor_column[td] = True
            joint_gain = layer_score(sim[ld], donor_column, weights) - old[ld]
            if ld != l:
                joint_gain += gain
            exchanges.append((-joint_gain, t, l, td, ld))
    return sorted(restores), sorted(exchanges)


def apply_change(baseline, item):
    mask = baseline.copy()
    mask[item[1], item[2]] = False
    if len(item) == 5:
        mask[item[3], item[4]] = True
    return mask


def self_check():
    """Compare local-gain enumeration with independent full-mask scoring."""
    rng = np.random.default_rng(20261103)
    sim = rng.normal(size=(3, 5, 5))
    baseline = np.ones((5, 3), dtype=bool)
    baseline[0] = False
    baseline[1, 0] = False
    baseline[2, 1] = False
    baseline[3, 2] = False
    baseline[4] = False
    checked = 0
    for weights in (np.ones(5), np.arange(1, 6, dtype=float) / 3):
        restores, exchanges = enumerate_changes(sim, baseline, weights, 1)
        base_score = mask_score(sim, baseline, weights)
        expected = []
        for add in np.argwhere(baseline):
            for drop in np.argwhere(~baseline):
                t, l = map(int, add)
                td, ld = map(int, drop)
                m = baseline.copy()
                m[t, l], m[td, ld] = False, True
                if m[0].any() or m[1, 0] or m.all(axis=1).any():
                    continue
                expected.append((t, l, td, ld))
        assert {x[1:] for x in exchanges} == set(expected)
        for item in restores + exchanges:
            mask = apply_change(baseline, item)
            validate(mask, 1)
            assert np.isclose(-item[0], mask_score(sim, mask, weights) - base_score,
                              rtol=1e-12, atol=1e-12)
            checked += 1
        assert np.isclose(-exchanges[0][0], max(
            mask_score(sim, apply_change(baseline, (0, *positions)), weights) - base_score
            for positions in expected), rtol=1e-12, atol=1e-12)
    return {"tiny_fixture_passed": True, "direct_score_checks": checked}


def build():
    checks = self_check()
    cliff = load_module("g50_frozen_cliff", CLIFF / "schedules.py")
    solver = load_module("g50_frozen_solver", ALLOCATION / "schedule_solver.py")
    sim, original, provenance = cliff.load_calibration()
    baseline = np.asarray(original["budgets"]["50"]["mask"], dtype=bool)
    validate(baseline)
    assert int((~baseline).sum()) == 165 and not baseline[-1].any()
    diagnostics = read(ALTERNATIVE / "CPU_DIAGNOSTICS.json")
    deltas = np.asarray(diagnostics["schedules"]["5.0"]["torch.bfloat16"]["deltas"], dtype=np.float64)
    weights = np.abs(deltas) / np.abs(deltas).mean()
    assert weights.shape == (10,) and np.isfinite(weights).all() and (weights > 0).all()
    objectives = {"plain": np.ones(10), "weighted": weights}
    baseline_scores = {name: mask_score(sim, baseline, w) for name, w in objectives.items()}
    base_counts = (~baseline).sum(axis=0)

    def describe(name, mask, **extra):
        validate(mask)
        scores = {key: mask_score(sim, mask, w) for key, w in objectives.items()}
        additions = np.argwhere(baseline & ~mask).astype(int).tolist()
        removals = np.argwhere(~baseline & mask).astype(int).tolist()
        counts = (~mask).sum(axis=0)
        return dict(name=name, mask=mask.tolist(), mask_true_means="cached_residual_reuse",
                    mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes(order="C")).hexdigest(),
                    mask_hash_encoding="uint8 C-order [step,layer], True=1",
                    action_layer_calls=int((~mask).sum()), calls_delta_vs_global50=int((~mask).sum()) - 165,
                    calls_per_step=(~mask).sum(axis=1).tolist(), calls_per_layer=counts.tolist(),
                    fresh_steps_per_layer=[np.flatnonzero(~mask[:, l]).tolist() for l in range(30)],
                    scores=scores, score_gains_vs_global50={k: v - baseline_scores[k] for k, v in scores.items()},
                    changed_layer_quota=bool(np.any(counts != base_counts)),
                    layer_quota_deltas=(counts - base_counts).tolist(),
                    terminal_all_30_fresh=bool(not mask[-1].any()),
                    changed_sites=int(np.sum(mask != baseline)),
                    positions_zero_based=dict(add_fresh=additions, remove_fresh=removals),
                    positions_one_based=dict(add_fresh=[[t+1, l+1] for t, l in additions],
                                             remove_fresh=[[t+1, l+1] for t, l in removals]),
                    action_error_measured=False, closed_loop_sr_measured=False,
                    deployment_latency_measured=False, **extra)

    local = {}
    for objective, w in objectives.items():
        restores, exchanges = enumerate_changes(sim, baseline, w)
        local[objective] = {}
        for kind, entries in (("restore1", restores), ("exchange1", exchanges)):
            top = []
            for rank, item in enumerate(entries[:5], 1):
                mask = apply_change(baseline, item)
                row = describe(f"g50_{kind}_{objective}_rank{rank}", mask,
                               objective=objective, rank=rank,
                               exhaustive_local_gain=float(-item[0]))
                assert np.isclose(row["score_gains_vs_global50"][objective], -item[0],
                                  rtol=1e-10, atol=1e-12)
                assert row["action_layer_calls"] == (166 if kind == "restore1" else 165)
                top.append(row)
            local[objective][kind] = dict(
                feasible_candidate_count=len(entries), top1_name=top[0]["name"], top5=top,
                optimality="All feasible single modifications enumerated; maximum stated calibration proxy under float64 scoring, not action quality or SR.",
                tie_rule="Descending unrounded float64 gain, then add_step/add_layer/remove_step/remove_layer ascending, all zero-based.",
                top1_gain_margin_to_second=float(entries[1][0] - entries[0][0]))

    references = []
    for quota_mode, objective in (("fixed", "plain"), ("fixed", "weighted"), ("free", "plain")):
        result = solver.solve_schedule(
            sim, 165, layer_counts=base_counts.tolist() if quota_mode == "fixed" else None,
            step_weights=objectives[objective], prefix_layers=3, require_step_coverage=True,
            terminal_anchor=False, time_limit_seconds=120., require_optimal=True)
        mask = np.asarray(result["mask"], dtype=bool)
        row = describe(f"g50_q{quota_mode}_{objective}_b165", mask,
                       objective=objective, quota_mode=quota_mode, solver_certificate=result,
                       role="diagnostic_MILP_reference_only_not_a_GPU_plan")
        assert row["action_layer_calls"] == 165
        assert quota_mode != "fixed" or not row["changed_layer_quota"]
        assert np.isclose(row["scores"][objective], result["weighted_score"], rtol=1e-12, atol=1e-10)
        references.append(row)

    for path in (Path(__file__).resolve(), CLIFF / "schedules.py", ALLOCATION / "schedule_solver.py",
                 ALTERNATIVE / "CPU_DIAGNOSTICS.json"):
        provenance["files"][str(path)] = sha(path)
    return dict(
        schema_version=1, experiment="global50_position_probe_20261103_v1",
        scope="CPU calibration-only candidate construction; no model forward, action-label reading, GPU plan or job submission.",
        hypothesis="Global50 need not optimize action error or SR; local position changes are testable candidates, not established improvements.",
        choice_of_objectives="Plain is the historical ACS proxy. Abs(delta_sigma) weighting is motivated by prior exploration, including the completed allocation screen; it is not an independent method discovery or confirmatory result.",
        input_labels_used_for_candidate_ranking=False, variants_have_action_or_sr_results=False,
        constraints=dict(step0_all_30_fresh=True, step1_first_3_layers_fresh=True,
                         every_step_at_least_one_fresh_layer=True, terminal_all_fresh_enforced=False,
                         layer_quotas_fixed_for_local_changes=False,
                         restore_calls=166, exchange_calls=165),
        weight_definition=dict(target_axis=2, formula="abs(delta_sigma) / mean(abs(delta_sigma))",
                               source_key="schedules/5.0/torch.bfloat16/deltas", deltas=deltas.tolist(),
                               weights=weights.tolist(), plain_weights=np.ones(10).tolist()),
        source_provenance=provenance, baseline=describe("global50", baseline),
        exhaustive_single_changes=local, milp_references=references,
        verification=checks,
        limitations=[
            "Higher calibration similarity does not establish lower action RMSE or higher SR.",
            "Single-modification optimality is local to G50; it is not a global schedule optimum.",
            "MILP certificates are for the finite proxy with solver tolerances, not policy optimality.",
            "The original 12-task/240-episode evaluation and completed allocation screen have already been inspected; do not reuse them as untouched confirmatory selection data.",
            "No G50 restore/exchange variant has been evaluated by this CPU preparation. Original G50 has historical measurements, which are not variant results.",
            "This file does not authorize or prescribe a GPU experiment or job submission."
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recompute and require exact JSON equality; do not write.")
    args = parser.parse_args()
    output = ROOT / "CANDIDATES.json"
    if not args.verify:
        assert not output.exists(), "Refusing to overwrite candidates; use --verify."
        assert not (ROOT / "MANIFEST.json").exists(), "Experiment already sealed."
    result = build()
    if args.verify:
        assert read(output) == result, "Recomputed candidates differ."
    else:
        with output.open("x") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"verified": args.verify, "path": str(output), "sha256": sha(output),
                      "local_top1_names": [d["top1_name"] for v in result["exhaustive_single_changes"].values() for d in v.values()],
                      "milp_references": [{"name": r["name"], "gain": r["score_gains_vs_global50"],
                                            "gap": r["solver_certificate"]["mip_gap"]} for r in result["milp_references"]]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
