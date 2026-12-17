"""Prepare a small, calibration-only repaired-budget frontier candidate bank.

No evaluation actions, RMSE, success labels or task-specific fitted selectors
are read. Existing frozen masks are copied exactly; new masks use the original
36-state calibration mean and the already-fixed integration-step weights.
True means reuse/skip, False means fresh computation.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
CLIFF = AUDITS / "cache_cliff_20261029_v1"
LEGACY = AUDITS / "global_dynamic_cache_20261025_v1"
ALLOCATION = AUDITS / "acs_allocation_20261101_v1"
VALUE = AUDITS / "dynamic_budget_value_20261103_v1"
ALTERNATIVE = AUDITS / "alternative_directions_20261031_v1"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build():
    pins = {}

    def pin(path, manifest=None):
        path = Path(path).resolve()
        digest = sha(path)
        if manifest is not None:
            manifest = Path(manifest).resolve()
            assert read(manifest)["files"][str(path)] == digest, path
            pins[str(manifest)] = sha(manifest)
        pins[str(path)] = digest
        return digest

    # Verify each imported executable/table against its pre-existing seal.
    for path in (CLIFF / "schedules.py",):
        pin(path, CLIFF / "MANIFEST.json")
    for path in (ALLOCATION / "schedule_solver.py", ALLOCATION / "SCHEDULES.json",
                 ALTERNATIVE / "CPU_DIAGNOSTICS.json"):
        pin(path, ALLOCATION / "MANIFEST.json")
    pin(VALUE / "SCHEDULES.json", VALUE / "MANIFEST.json")
    pin(LEGACY / "SCHEDULES.json", LEGACY / "MANIFEST.json")
    pin(Path(__file__).resolve())
    cliff = load_module("frontier_frozen_cliff", CLIFF / "schedules.py")
    solver = load_module("frontier_frozen_solver", ALLOCATION / "schedule_solver.py")
    sim, original, calibration = cliff.load_calibration()
    assert sim.shape == (30, 10, 10) and len(calibration["calibration_ids"]) == 36
    pins.update(calibration["files"])
    allocation = read(ALLOCATION / "SCHEDULES.json")
    allocated = {row["name"]: row for row in allocation["arms"]}
    value = {row["name"]: row for row in read(VALUE / "SCHEDULES.json")["arms"]}
    diagnostics = read(ALTERNATIVE / "CPU_DIAGNOSTICS.json")
    deltas = np.asarray(diagnostics["schedules"]["5.0"]["torch.bfloat16"]["deltas"], dtype=np.float64)
    weights = np.abs(deltas) / np.abs(deltas).mean()
    assert np.array_equal(weights, np.asarray(allocation["weights"])), "Frozen weights changed"
    arms, alias_records, aliases, by_hash = [], [], {}, {}

    def add(name, mask, calls, family, source, **metadata):
        mask = cliff.validate_mask(np.asarray(mask, dtype=bool), calls)
        assert not mask[0].any() and not mask[1, :3].any()
        digest = hashlib.sha256(mask.astype(np.uint8).tobytes(order="C")).hexdigest()
        row = dict(name=name, calls=calls, mask=mask.tolist(), family=family,
                   source=source, mask_sha256=digest, cache_dtype="bfloat16",
                   calls_per_step=(~mask).sum(1).tolist(),
                   updates_per_layer=(~mask).sum(0).tolist(),
                   terminal_all_30_fresh=bool(not mask[-1].any()),
                   calibration_score=cliff.mask_score(sim, mask),
                   weighted_calibration_score=cliff.mask_score(sim * weights[None, None, :], mask),
                   aliases=[], **metadata)
        if digest in by_hash:
            canonical = by_hash[digest]
            canonical["aliases"].append(name)
            aliases[name] = canonical["name"]
            alias_records.append(dict(row, duplicate_of=canonical["name"]))
        else:
            arms.append(row)
            by_hash[digest] = row
        print("PREPARED", name, calls, digest, "alias=" + aliases.get(name, "none"), flush=True)
        return row

    def reuse(name, source_row, source_file, family, **metadata):
        row = add(name, source_row["mask"], source_row["calls"], family,
                  dict(kind="frozen_mask_copy", file=str(source_file),
                       file_sha256=pins[str(source_file)], name=source_row["name"]), **metadata)
        assert row["mask_sha256"] == source_row["mask_sha256"]
        return row

    add("full", np.zeros((10, 30), dtype=bool), 300, "full_reference",
        dict(kind="all_fresh", definition="All 10 denoising steps x 30 action layers fresh"))
    for nominal, calls in ((50, 165), (60, 138), (65, 124), (70, 111), (75, 97)):
        add(f"global{nominal}", original["budgets"][str(nominal)]["mask"], calls,
            "raw_acs", dict(kind="frozen_mask_copy", file=str(LEGACY / "SCHEDULES.json"),
                            file_sha256=pins[str(LEGACY / "SCHEDULES.json")],
                            key=f"budgets/{nominal}/mask"), nominal_skip_percent=nominal)
    reuse("g50_exchange1_weighted", value["g50_exchange1_weighted"], VALUE / "SCHEDULES.json",
          "equal_budget_exchange", objective="integration_weighted_similarity",
          exchange_scope="Existing exhaustive best single exchange on the G50 calibration proxy",
          matched_to="global50")
    reuse("exchange1", allocated["exchange1"], ALLOCATION / "SCHEDULES.json",
          "equal_budget_exchange", objective="plain_similarity",
          exchange_scope="Existing G60-to-G50 directed greedy single exchange", matched_to="global60")
    reference = np.asarray(original["budgets"]["50"]["mask"], dtype=bool)
    for nominal, calls in ((65, 124), (70, 111), (75, 97)):
        baseline = np.asarray(original["budgets"][str(nominal)]["mask"], dtype=bool)
        exchanged, traces = cliff.exchange_path(sim, baseline, reference, counts=(1,))
        mask = exchanged[1]
        assert np.sum(mask != baseline) == 2
        add(f"g{nominal}_exchange1_plain_b{calls}", mask, calls, "equal_budget_exchange",
            dict(kind="calibration_only_generated", function="cache_cliff.schedules.exchange_path",
                 file=str(CLIFF / "schedules.py"), file_sha256=pins[str(CLIFF / "schedules.py")],
                 baseline=f"global{nominal}", destination_reference="global50", counts=[1]),
            objective="plain_similarity", exchanges=traces[1], matched_to=f"global{nominal}",
            exchange_scope="One jointly ranked G50-only destination/raw-only donor pair; total calls fixed; not a global optimum")
    reuse("g50_qfixed_weighted_b165", value["g50_qfixed_weighted_b165"], VALUE / "SCHEDULES.json",
          "fixed_quota_weighted", objective="integration_weighted_similarity", matched_to="global50")
    for calls in (138, 124):
        name = f"qfixed_weighted_b{calls}"
        reuse(name, allocated[name], ALLOCATION / "SCHEDULES.json", "fixed_quota_weighted",
              objective="integration_weighted_similarity", matched_to="global60" if calls == 138 else "global65")
    reuse("qfree_weighted_b124", allocated["qfree_weighted_b124"], ALLOCATION / "SCHEDULES.json",
          "free_quota_weighted", objective="integration_weighted_similarity", matched_to="global65")
    for nominal, calls in ((70, 111), (75, 97)):
        counts = cliff.quotas(nominal).astype(int).tolist()
        assert sum(counts) == calls
        for terminal in (False, True):
            name = f"terminal_plain_b{calls}" if terminal else f"qfixed_weighted_b{calls}"
            started = time.monotonic()
            result = solver.solve_schedule(
                sim, calls, layer_counts=None if terminal else counts,
                step_weights=None if terminal else weights, prefix_layers=3,
                require_step_coverage=True, terminal_anchor=terminal,
                time_limit_seconds=120., require_optimal=True)
            row = add(name, result["mask"], calls, "terminal_plain" if terminal else "fixed_quota_weighted",
                      dict(kind="calibration_only_generated", function="schedule_solver.solve_schedule",
                           file=str(ALLOCATION / "schedule_solver.py"),
                           file_sha256=pins[str(ALLOCATION / "schedule_solver.py")]),
                      nominal_skip_percent=nominal, matched_to=f"global{nominal}",
                      objective="plain_similarity" if terminal else "integration_weighted_similarity",
                      quota_mode="free" if terminal else "fixed", solver=result,
                      preparation_seconds=time.monotonic() - started)
            assert row["terminal_all_30_fresh"] if terminal else row["updates_per_layer"] == counts
    assert len(arms) + len(alias_records) == 19
    assert len({row["name"] for row in arms + alias_records}) == 19
    assert set(row["calls"] for row in arms) == {300, 165, 138, 124, 111, 97}
    return dict(schema_version=1, experiment=ROOT.name, arms=arms, aliases=aliases,
                alias_records=alias_records, requested_arm_count=19, unique_arm_count=len(arms),
                mask_semantics="bool[10,30]; True=cached residual reuse/skip; False=fresh computation",
                mask_hash_encoding="sha256 of uint8 C-order mask[step,layer]",
                common_prefix=dict(step0_all_30_fresh=True, step1_first_3_fresh=True,
                                   fresh_calls=33, every_step_at_least_one_fresh=True),
                cost_scope="Actual fresh action-layer calls per inference; excludes world/video and other fixed costs",
                selection="Predeclared calibration-only construction; no evaluation actions/errors/SR labels read",
                exchange_comparability="165 uses the existing weighted exhaustive single exchange; all lower budgets use plain directed exchange toward G50. These are related corrections, not one identical exchange objective.",
                weights=dict(definition="abs(delta_sigma)/mean(abs(delta_sigma))", deltas=deltas.tolist(),
                             values=weights.tolist(), source=str(ALTERNATIVE / "CPU_DIAGNOSTICS.json"),
                             source_key="schedules/5.0/torch.bfloat16/deltas"),
                calibration=dict(ids=calibration["calibration_ids"], tasks=calibration["calibration_tasks"],
                                 mean_source=str(LEGACY / "similarity.npy"), states=36),
                provenance=dict(files=pins),
                optimality_scope="Solver certificates concern the frozen similarity proxy and constraints, not RMSE or closed-loop SR",
                gpu_quality_results_available=False, closed_loop_sr_measured=False,
                deployment_latency_measured=False)


def main():
    target = ROOT / "SCHEDULES.json"
    assert not target.exists(), "Do not overwrite a prepared bank"
    bank = build()
    with target.open("x") as stream:
        json.dump(bank, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("BANK_COMPLETE", target, bank["unique_arm_count"], "unique", sha(target), flush=True)


if __name__ == "__main__":
    main()
