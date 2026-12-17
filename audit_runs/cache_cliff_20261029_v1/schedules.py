"""Calibration-only schedules for the Global50--60 cache cliff experiment.

True means reuse a cached residual; False means recompute.  No evaluation
inputs, actions, errors, or success labels are read by this module.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "global_dynamic_cache_20261025_v1"
BASE = ROOT.parent / "action_residual_acs_20261019_v1"
CAL = BASE / "attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c"
BUDGETS = (50, 52, 54, 56, 58, 60)
RECOVERY_COUNTS = (1, 3, 5, 10)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def protected(step, layer):
    return step == 0 or (step == 1 and layer < 3)


def validate_mask(mask, calls=None):
    mask = np.asarray(mask)
    assert mask.shape == (10, 30) and mask.dtype == np.bool_
    assert not mask[0].any() and not mask[1, :3].any()
    assert not mask.all(axis=1).any(), "A denoising step has no fresh computation"
    if calls is not None:
        assert int((~mask).sum()) == calls
    return mask


def schedule_score(sim, updates):
    return sum(float(sim[a, a:b].sum())
               for a, b in zip(updates, list(updates[1:]) + [len(sim)]))


def mask_score(sim, mask):
    return sum(schedule_score(sim[layer], np.flatnonzero(~mask[:, layer]).tolist())
               for layer in range(30))


def optimal_updates(similarity, count):
    """Original ACS exact segmentation, including its lexicographic tie rule."""
    sim = np.asarray(similarity, dtype=np.float64)
    n = len(sim)
    assert sim.shape == (n, n) and np.isfinite(sim).all() and 1 <= count <= n
    costs = {(a, b): float(sim[a, a:b].sum())
             for a in range(n) for b in range(a + 1, n + 1)}
    dp = {(1, end): (costs[0, end], (0,)) for end in range(1, n + 1)}
    for k in range(2, count + 1):
        for end in range(k, n + 1):
            best = None
            for start in range(k - 1, end):
                previous, path = dp[k - 1, start]
                candidate = (previous + costs[start, end], path + (start,))
                if best is None or candidate[0] > best[0] or (
                        candidate[0] == best[0] and candidate[1] < best[1]):
                    best = candidate
            dp[k, end] = best
    return list(dp[count, n][1]), float(dp[count, n][0])


def quotas(budget):
    """Exactly reproduce the existing fixed-mask-derived layer quotas."""
    fraction = Fraction(budget, 100)
    mask = np.zeros((10, 30), dtype=bool)
    for step in range(1, 10):
        count = (int(fraction * 30 * step + Fraction(1, 2))
                 - int(fraction * 30 * (step - 1) + Fraction(1, 2)))
        for j in range(count):
            mask[step, (7 * j + 11 * (step - 1)) % 30] = True
    return (~mask).sum(axis=0)


def standard_acs(sim, budget):
    """Reproduce global_dynamic_cache/prepare.solve, without importing it."""
    counts = quotas(budget)
    mask = np.ones((10, 30), dtype=bool)
    for layer, count in enumerate(counts):
        if layer < 3:
            tail, _ = optimal_updates(sim[layer, 1:, 1:], int(count) - 1)
            updates = [0] + [step + 1 for step in tail]
        else:
            updates, _ = optimal_updates(sim[layer], int(count))
        mask[updates, layer] = False
    repairs = []
    for target in range(1, 10):
        if not mask[target].all():
            continue
        options = []
        for layer in range(30):
            old = np.flatnonzero(~mask[:, layer]).tolist()
            for donor in old:
                if protected(donor, layer) or (~mask[donor]).sum() <= 1:
                    continue
                new = sorted(set(old) - {donor} | {target})
                loss = schedule_score(sim[layer], old) - schedule_score(sim[layer], new)
                options.append((loss, layer, donor))
        loss, layer, donor = min(options)
        mask[target, layer] = False
        mask[donor, layer] = True
        repairs.append(dict(layer=int(layer), donor=int(donor), target=int(target),
                            loss=float(loss)))
    validate_mask(mask, int(counts.sum()))
    assert np.array_equal((~mask).sum(axis=0), counts)
    return mask, repairs


def nested_deletions(sim, source, target_calls):
    """Delete one update at a time, minimizing calibration score loss.

    Only total calls match ACS: per-layer quotas are deliberately not imposed,
    since they need not be nested across the original nominal budget levels.
    """
    mask = validate_mask(np.array(source, dtype=bool, copy=True))
    target_calls = sorted(set(map(int, target_calls)), reverse=True)
    assert target_calls and target_calls[0] <= int((~mask).sum())
    masks, traces, trace = {}, {}, []
    for target in target_calls:
        while int((~mask).sum()) > target:
            options = []
            for layer in range(30):
                old = np.flatnonzero(~mask[:, layer]).tolist()
                old_score = schedule_score(sim[layer], old)
                for step in old:
                    if protected(step, layer) or (~mask[step]).sum() <= 1:
                        continue
                    new = [value for value in old if value != step]
                    loss = old_score - schedule_score(sim[layer], new)
                    options.append((loss, step, layer))
            if not options:
                raise ValueError("No valid nested deletion remains")
            loss, step, layer = min(options)
            mask[step, layer] = True
            trace.append(dict(step=int(step), layer=int(layer), score_loss=float(loss)))
        validate_mask(mask, target)
        masks[target], traces[target] = mask.copy(), list(trace)
    return masks, traces


def restoration_path(sim, source, reference, counts=RECOVERY_COUNTS):
    """Restore G50-only updates to G60, ranked by marginal calibration gain."""
    mask = validate_mask(np.array(source, dtype=bool, copy=True))
    missing = set(map(tuple, np.argwhere(mask & ~reference).tolist()))
    counts = sorted(set(map(int, counts)))
    assert counts and counts[0] >= 1 and counts[-1] <= len(missing)
    original_calls = int((~mask).sum())
    masks, traces, trace = {}, {}, []
    for count in range(1, counts[-1] + 1):
        options = []
        for step, layer in sorted(missing):
            old = np.flatnonzero(~mask[:, layer]).tolist()
            gain = (schedule_score(sim[layer], sorted(old + [step]))
                    - schedule_score(sim[layer], old))
            options.append((-gain, step, layer))
        negative_gain, step, layer = min(options)
        mask[step, layer] = False
        missing.remove((step, layer))
        trace.append(dict(step=int(step), layer=int(layer), score_gain=float(-negative_gain)))
        if count in counts:
            validate_mask(mask, original_calls + count)
            masks[count], traces[count] = mask.copy(), list(trace)
    return masks, traces


def exchange_path(sim, source, reference, counts=RECOVERY_COUNTS):
    """Greedy equal-cost exchange of G60-only for G50-only update positions.

    Each pair is ranked jointly using the original calibration score. Donors
    and destinations may be in different layers, so only total calls are held
    fixed. Every intermediate mask retains the common prefix and fresh work
    at every denoising step. This is a diagnostic path, not an optimality claim.
    """
    mask = validate_mask(np.array(source, dtype=bool, copy=True))
    missing = set(map(tuple, np.argwhere(mask & ~reference).tolist()))
    donors = set(map(tuple, np.argwhere(~mask & reference).tolist()))
    counts = sorted(set(map(int, counts)))
    assert counts and counts[0] >= 1 and counts[-1] <= min(len(missing), len(donors))
    original_calls = int((~mask).sum())
    masks, traces, trace = {}, {}, []
    for count in range(1, counts[-1] + 1):
        old_updates = {layer: np.flatnonzero(~mask[:, layer]).tolist()
                       for layer in range(30)}
        old_scores = {layer: schedule_score(sim[layer], updates)
                      for layer, updates in old_updates.items()}
        fresh = (~mask).sum(axis=1)
        options = []
        for added_step, added_layer in sorted(missing):
            for donor_step, donor_layer in sorted(donors):
                if protected(donor_step, donor_layer):
                    continue
                if fresh[donor_step] <= 1 and added_step != donor_step:
                    continue
                changed = {added_layer, donor_layer}
                updates = {layer: list(old_updates[layer]) for layer in changed}
                updates[donor_layer].remove(donor_step)
                updates[added_layer].append(added_step)
                gain = sum(schedule_score(sim[layer], sorted(updates[layer]))
                           - old_scores[layer] for layer in changed)
                options.append((-gain, added_step, added_layer, donor_step, donor_layer))
        if not options:
            raise ValueError("No valid exchange remains")
        neg_gain, added_step, added_layer, donor_step, donor_layer = min(options)
        mask[added_step, added_layer] = False
        mask[donor_step, donor_layer] = True
        missing.remove((added_step, added_layer))
        donors.remove((donor_step, donor_layer))
        trace.append(dict(add_step=int(added_step), add_layer=int(added_layer),
                          remove_step=int(donor_step), remove_layer=int(donor_layer),
                          score_gain=float(-neg_gain)))
        validate_mask(mask, original_calls)
        if count in counts:
            masks[count], traces[count] = mask.copy(), list(trace)
    return masks, traces


def load_calibration():
    """Verify and reconstruct the original 36-state calibration mean."""
    legacy_manifest = read(LEGACY / "MANIFEST.json")
    provenance = {str(LEGACY / "MANIFEST.json"): sha(LEGACY / "MANIFEST.json")}

    def pin(path, expected=None):
        path = Path(path)
        actual = sha(path)
        recorded = legacy_manifest["files"].get(str(path))
        assert recorded is not None, f"Not in original manifest: {path}"
        assert actual == recorded and (expected is None or actual == expected), path
        provenance[str(path)] = actual

    for path in (LEGACY / "SCHEDULES.json", LEGACY / "similarity.npy",
                 LEGACY / "prepare.py", BASE / "protocol.py"):
        pin(path)
    original = read(LEGACY / "SCHEDULES.json")
    assert sha(LEGACY / "similarity.npy") == original["similarity_sha256"]
    assert len(original["calibration_ids"]) == 36
    assert original["calibration_tasks"] == list(range(12))
    pin(BASE / "INPUTS.json")
    records = read(BASE / "INPUTS.json")["states"]
    calibration = [row for row in records if row["episode_rank"] == 0]
    assert [row["id"] for row in calibration] == original["calibration_ids"]
    assert Counter(row["task_index"] for row in calibration) == Counter({i: 3 for i in range(12)})
    similarities = []
    for row in calibration:
        directory = CAL / "features/calibration" / f"state_{row['id']:03d}"
        pin(directory / "COMPLETE.json")
        receipt = read(directory / "COMPLETE.json")
        pin(directory / "similarities.npz", receipt["files"]["similarities.npz"])
        with np.load(directory / "similarities.npz", allow_pickle=False) as values:
            similarities.append(values["cosine"])
    reconstructed = np.mean(similarities, axis=0, dtype=np.float64)
    stored = np.load(LEGACY / "similarity.npy", allow_pickle=False)
    assert stored.shape == (30, 10, 10) and np.isfinite(stored).all()
    assert np.array_equal(reconstructed, stored), "Calibration mean changed"
    return stored, original, dict(
        files=provenance, calibration_ids=original["calibration_ids"],
        calibration_tasks=original["calibration_tasks"],
        selection_data="Original 36 calibration states only; no evaluation actions or errors",
        calibration_mean_reconstructed=True)


def build_bank():
    """Return JSON-serializable {arms: [...], provenance: {...}}."""
    sim, original, provenance = load_calibration()
    arms = []

    def add(name, family, mask, **metadata):
        mask = validate_mask(mask)
        arms.append(dict(name=name, family=family, calls=int((~mask).sum()),
                         mask=mask.tolist(), updates_per_layer=(~mask).sum(axis=0).tolist(),
                         calls_per_step=(~mask).sum(axis=1).tolist(),
                         calibration_score=mask_score(sim, mask), **metadata))

    add("full", "full", np.zeros((10, 30), dtype=bool), nominal_budget=0)
    acs = {}
    for budget in BUDGETS:
        mask, repairs = standard_acs(sim, budget)
        acs[budget] = mask
        if str(budget) in original["budgets"]:
            assert np.array_equal(mask, original["budgets"][str(budget)]["mask"]), budget
        add(f"global{budget}", "acs", mask, nominal_budget=budget, repairs=repairs,
            layer_quota_policy="Original fixed-mask-derived ACS per-layer quotas",
            reproduces_legacy=(budget in (50, 60)))

    calls = {budget: int((~mask).sum()) for budget, mask in acs.items()}
    nested, traces = nested_deletions(sim, acs[50], [calls[b] for b in BUDGETS[1:]])
    for budget in BUDGETS[1:]:
        add(f"nested{budget}", "nested", nested[calls[budget]], nominal_budget=budget,
            matched_to=f"global{budget}", source="global50", deletions=traces[calls[budget]],
            layer_quota_policy="Only total calls match ACS; per-layer quotas may differ",
            ranking="Greedy minimum anchored-similarity loss on original calibration mean")

    restored, traces = restoration_path(sim, acs[60], acs[50])
    for count in RECOVERY_COUNTS:
        add(f"restore{count}", "restore", restored[count], source="global60",
            restored_calls=count, restores=traces[count],
            ranking="Greedy maximum marginal calibration score gain among G50-only updates")

    exchanged, traces = exchange_path(sim, acs[60], acs[50])
    for count in RECOVERY_COUNTS:
        add(f"exchange{count}", "exchange", exchanged[count], source="global60",
            exchanged_calls=count, exchanges=traces[count], matched_to="global60",
            layer_quota_policy="Total calls fixed; exchange may move calls between layers",
            ranking="Greedy joint calibration score gain; G50-only destination, G60-only donor")

    missing = acs[60] & ~acs[50]
    for step in range(1, 10):
        layers = np.flatnonzero(missing[step]).tolist()
        if not layers:
            continue
        mask = acs[60].copy()
        mask[step, layers] = False
        add(f"restore_step{step}", "restore_step", mask, source="global60",
            step_index=step, step_number=step + 1, restored_layers=layers,
            restored_calls=len(layers), ranking="All G50-only updates in this step; no label selection")

    names = [arm["name"] for arm in arms]
    assert len(names) == len(set(names))
    unique_masks = {}
    for arm in arms:
        digest = hashlib.sha256(np.asarray(arm["mask"], dtype=np.uint8).tobytes()).hexdigest()
        arm["mask_sha256"] = digest
        arm["duplicate_of"] = unique_masks.get(digest)
        unique_masks.setdefault(digest, arm["name"])
    provenance.update(
        common_prefix="step0 all30 + step1 first3; zero-indexed steps and layers",
        mask_semantics="True=reuse cached residual; False=recompute",
        nominal_budget_semantics="Nominal fraction skipped among 270 eligible calls; actual calls reported",
        global50_to_global60=dict(
            removed_updates=int((acs[60] & ~acs[50]).sum()),
            added_updates=int((~acs[60] & acs[50]).sum()),
            net_removed_calls=calls[50] - calls[60]),
        no_claims=["Nested and exchange paths are greedy, not globally optimal",
                   "Calibration similarity is a scheduling proxy, not measured action error",
                   "Restore arms add compute and do not establish matched-cost improvement"])
    return dict(arms=arms, provenance=provenance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "SCHEDULES.json")
    args = parser.parse_args()
    assert not args.output.exists(), f"Refusing to overwrite {args.output}"
    result = build_bank()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(dict(output=str(args.output), arms=len(result["arms"]),
                          costs={arm["name"]: arm["calls"] for arm in result["arms"]}), indent=2))


if __name__ == "__main__":
    main()
