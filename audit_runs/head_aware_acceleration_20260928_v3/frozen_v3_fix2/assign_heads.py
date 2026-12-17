"""Freeze v3 head rules using only archived episode-0 joint probabilities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent.parent
V2 = AUDIT / "action_head_interaction_20260927_v2" / "results_v2"
RULES = ("FULL", "ACTION_ONLY", "VIDEO_ONLY", "VIDEO_PLUS_LOCAL_ACTION")
TAUS = (0.001, 0.01, 0.05)
SEEDS = (3407, 3408, 3409)


def masks() -> np.ndarray:
    m = np.ones((4, 32, 130), dtype=bool)
    m[1, :, :98] = False
    m[2, :, 98:] = False
    for q in range(32):
        m[3, q, 98:] = np.abs(np.arange(32) - q) <= 2
    assert np.all(m[[0, 1, 3]][:, np.arange(32), 98 + np.arange(32)])
    assert np.array_equal(m[3, 0, 98:].nonzero()[0], np.arange(3))
    assert np.array_equal(m[3, 31, 98:].nonzero()[0], np.arange(29, 32))
    return m


def classify(risk: np.ndarray, mask: np.ndarray, tau: float) -> np.ndarray:
    # Fewest retained connections, then the fixed RULES order. FULL is fallback.
    counts = mask.sum(axis=(1, 2)).astype(int)
    result = np.zeros((30, 24), dtype=np.uint8)
    for l in range(30):
        for h in range(24):
            eligible = [r for r in range(1, 4) if risk[r - 1, l, h] <= tau]
            result[l, h] = min(eligible, key=lambda r: (counts[r], r)) if eligible else 0
    return result


def random_assignments(classes: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = classes.copy()
    for l in range(30):
        out[l] = classes[l, rng.permutation(24)]
    assert np.array_equal(np.sort(out, axis=1), np.sort(classes, axis=1))
    return out


def uniform_masks(classes: np.ndarray, rules: np.ndarray) -> np.ndarray:
    out = np.zeros((30, 24, 32, 130), dtype=bool)
    for l in range(30):
        for q in range(32):
            budget = int(rules[classes[l], q].sum())
            base, remainder = divmod(budget, 24)
            assert 1 <= base <= 130
            for h in range(24):
                target = base + int(h < remainder)
                self_key = 98 + q
                out[l, h, q, self_key] = True
                if target > 1:
                    pool = np.r_[np.arange(self_key), np.arange(self_key + 1, 130)]
                    picks = np.floor((np.arange(target - 1) + .5) * len(pool) / (target - 1)).astype(int)
                    out[l, h, q, pool[picks]] = True
                assert int(out[l, h, q].sum()) == target
            assert int(out[l, :, q].sum()) == budget
            assert int(np.ptp(out[l, :, q].sum(-1))) <= 1
    return out


def discovery_states(states: list[dict]) -> list[dict]:
    discovery = [s for s in states if s["key"][2] == 0]
    assert len(discovery) == 36 and all(s["phase"] == "discovery" for s in discovery)
    return discovery


def load_risk(states: list[dict]) -> np.ndarray:
    discovery = discovery_states(states)
    per_rule = [[] for _ in range(3)]
    for state in discovery:
        path = V2 / "per_state_descriptors" / f"state{state['id']:04d}.npz"
        with np.load(path, allow_pickle=False) as data:
            p = data["p"]
            assert p.shape == (10, 30, 24, 32, 130)
            assert np.all(data["visible"] == [98, 32])
            video_deleted = p[..., :98].sum(-1)
            action_deleted = p[..., 98:].sum(-1)
            local_deleted = np.empty_like(action_deleted)
            for q in range(32):
                keep = np.abs(np.arange(32) - q) <= 2
                local_deleted[..., q] = p[..., q, 98:][..., ~keep].sum(-1)
            for target, mass in zip(per_rule, (video_deleted, action_deleted, local_deleted)):
                target.append(mass.transpose(0, 3, 1, 2).reshape(-1, 30, 24))
    # np.quantile uses linear interpolation, fixed here for reproducibility.
    return np.stack([np.quantile(np.concatenate(x), .99, axis=0, method="linear") for x in per_rule])


def main(output: Path) -> None:
    assert not output.exists(), output
    states = json.loads((HERE / "INPUTS.json").read_text())["states"]
    assert len(states) == 108
    rule_masks = masks()
    risk = load_risk(states)
    output.mkdir(parents=True)
    np.save(output / "rule_masks.npy", rule_masks)
    np.save(output / "risk_p99.npy", risk)
    records = []
    for tau in TAUS:
        name = f"tau_{tau:g}"
        classes = classify(risk, rule_masks, tau)
        np.save(output / f"{name}_head_aware.npy", classes)
        uniform = uniform_masks(classes, rule_masks)
        np.save(output / f"{name}_uniform_budget.npy", uniform)
        budget = rule_masks[classes].sum(axis=(1, 2, 3))
        assert np.array_equal(budget, uniform.sum(axis=(1, 2, 3)))
        for seed in SEEDS:
            random = random_assignments(classes, seed)
            np.save(output / f"{name}_random_{seed}.npy", random)
            assert np.array_equal(rule_masks[random].sum(axis=(1, 2, 3)), budget)
        records.append(dict(tau=tau, name=name,
                            counts={rule: int((classes == i).sum()) for i, rule in enumerate(RULES)},
                            layer_connection_budget=budget.astype(int).tolist(),
                            total_connections_per_query_all_layers=int(budget.sum()),
                            uniform_exact_budget=True, seeds=list(SEEDS)))
    manifest = dict(source="v2 archived joint attention P, episode 0 only",
                    discovery_state_ids=[int(s["id"]) for s in states if s["key"][2] == 0],
                    confirmation_state_ids=[int(s["id"]) for s in states if s["key"][2] != 0],
                    p99_definition="numpy.quantile(method=linear) over state/step/query for each head",
                    rule_order=list(RULES), tie_break="fewest retained connections, then RULES order",
                    local_radius=2, candidate_thresholds=list(TAUS), assignments=records)
    manifest["files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob("*.npy")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
