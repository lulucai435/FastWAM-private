"""Small CPU checks of prefix constraints, causality and offline controls."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import strict_governor as sg
import evaluate as ev


class StrictBudgetTests(unittest.TestCase):
    def test_no_borrowing_and_future_invariance(self):
        costs = np.asarray([124, 138, 165])
        scores = np.tile([9., 0., 10.], (12, 1))
        selected, trace = sg.replay(scores, costs, 138)
        np.testing.assert_array_equal(selected[:3], [0, 0, 2])
        self.assertTrue(sg.prefix_feasible(selected, costs, 138))
        self.assertEqual(trace[0]["available_calls_before"], 138)
        self.assertEqual(trace[0]["credit_after"], 14)
        changed = scores.copy()
        changed[5:] = [100., -100., 0.]
        second, _ = sg.replay(changed, costs, 138)
        np.testing.assert_array_equal(selected[:5], second[:5])
        with self.assertRaises(ValueError):
            sg.Ledger(138, costs, spent=-1)
        with self.assertRaises(ValueError):
            sg.Ledger(123, costs)
        rng = np.random.default_rng(8)
        for target in (138, 150):
            selected, records = sg.replay(rng.normal(size=(100, 3)), costs, target)
            self.assertTrue(sg.prefix_feasible(selected, costs, target))
            self.assertTrue(all(r["downgraded_calls"] >= 0 for r in records))

    def test_offline_oracles_match_tiny_bruteforce(self):
        costs = np.asarray([124, 138, 165])
        errors = np.asarray([[.10, .08, .001], [.002, .04, .05], [.03, .02, .01], [.08, .04, .003]])
        for n in (1, 4):
            for target in (138, 150):
                for prefix in (True, False):
                    chosen = sg.offline_oracle(errors[:n], costs, target, require_prefix=prefix)
                    feasible = [np.asarray(p) for p in itertools.product(range(3), repeat=n)
                                if costs[list(p)].sum() <= target * n and
                                (not prefix or sg.prefix_feasible(p, costs, target))]
                    best = min(errors[np.arange(n), p].sum() for p in feasible)
                    self.assertAlmostEqual(errors[np.arange(n), chosen].sum(), best, places=14)

    def test_conditional_random_histogram_and_shortfall(self):
        costs, selected = np.asarray([124, 138, 165]), np.asarray([0, 0, 2, 1])
        errors = np.asarray([[.1, .03, .02], [.03, .08, .02], [.04, .03, .01], [.06, .04, .02]])
        permutations = {tuple(p) for p in itertools.permutations(selected)}
        feasible = [np.asarray(p) for p in permutations if sg.prefix_feasible(p, costs, 138)]
        expected = np.mean([errors[np.arange(4), p].mean() for p in feasible])
        result = sg.random_histogram(errors, selected, costs, 138, ["a", "a", "b", "b"],
                                    within_task=False, seed=4, wanted=1000, max_attempts=50000)
        self.assertEqual(result["accepted"], 1000)
        self.assertTrue(result["every_accepted_prefix_verified"])
        self.assertAlmostEqual(result["prefix_feasible_expected_mean_rmse"], expected, delta=.001)
        self.assertFalse(result["causal_policy"])
        tiny = sg.random_histogram(errors, np.ones(4, int), costs, 138, ["a", "a", "b", "b"],
                                  within_task=True, seed=4, wanted=1000, max_attempts=3)
        self.assertEqual(tiny["accepted"], 3)
        self.assertFalse(tiny["reached_requested_count"])
        self.assertEqual(tiny["unique_accepted_assignments"], 1)

    def test_orders_are_fixed_and_label_free(self):
        rows = [dict(task_name=name, state_id=str(i)) for i, name in enumerate(["a", "a", "b", "b", "c", "c"])]
        orders = sg.fixed_orders(rows, 20261104)
        self.assertEqual(orders, sg.fixed_orders(rows, 20261104))
        self.assertEqual(orders["source_order"], list(range(6)))
        interleaved = orders["seeded_task_interleaved"]
        self.assertEqual(len({rows[i]["task_name"] for i in interleaved[:3]}), 3)
        self.assertEqual(sorted(interleaved), list(range(6)))

    def test_labels_cannot_change_any_governed_decision(self):
        class FrozenFixture:
            FEATURE_GROUPS = {"input_only": ("input",), "prefix_control": ("input", "prefix"),
                              "plus_world": ("input", "prefix", "world")}

            @staticmethod
            def feature_matrix(features, method):
                return np.concatenate([features[k] for k in FrozenFixture.FEATURE_GROUPS[method]], axis=1)

            @staticmethod
            def ridge_predict(model, values):
                x = values.mean(axis=1)
                return np.stack([.01 + x * .001, .02 - x * .002, .04 + x * .001], axis=1)

            @staticmethod
            def predict_one(fit, features, method, target):
                return fit["candidate_names"][2 if features["motion"] < .4 else 1]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [dict(state_id=str(i), task_name="a" if i < 2 else "b", episode_index=i // 2) for i in range(4)]
            meta = dict(states=rows, candidate_names=["cheap", "middle", "high"])
            ev.dump(root / "DATASET.json", meta)
            arrays = dict(input=np.arange(4)[:, None].astype(float), prefix=np.ones((4, 1)), world=np.full((4, 1), 2.),
                          motion=np.arange(4) / 4, calls=np.tile([124, 138, 165], (4, 1)),
                          rmse8=np.arange(12).reshape(4, 3) / 1000, rmse32=np.arange(12).reshape(4, 3) / 900)
            np.savez(root / "DATASET.npz", **arrays)
            fit = dict(candidate_names=meta["candidate_names"], candidate_costs=[124, 138, 165],
                models={name: {} for name in FrozenFixture.FEATURE_GROUPS},
                policy_configs={name: {str(t): dict(penalty=.00001) for t in ev.TARGETS} for name in FrozenFixture.FEATURE_GROUPS},
                baselines={str(t): dict(best_static=dict(index=1), state_blind_mixture=dict(probabilities=[0., .6, .4])) for t in ev.TARGETS})
            orders = sg.fixed_orders(rows, 20261104)
            spec = dict(path=str(root), tasks=2, orders={k: dict(indices=v, state_ids=[str(i) for i in v]) for k, v in orders.items()})
            protocol = dict(targets=list(ev.TARGETS), methods=list(ev.METHODS), random_controls=dict(requested_accepted=10, max_attempts=100))
            _, first = ev.evaluate_dataset("fixture", spec, fit, FrozenFixture, protocol)
            arrays["rmse8"] = np.flip(arrays["rmse8"], axis=1) * 10
            arrays["rmse32"] = np.flip(arrays["rmse32"], axis=1) * 10
            np.savez(root / "DATASET.npz", **arrays)
            _, second = ev.evaluate_dataset("fixture", spec, fit, FrozenFixture, protocol)
            for a, b in zip(first, second):
                self.assertEqual({k: v for k, v in a.items() if k not in ("rmse8", "rmse32")},
                                 {k: v for k, v in b.items() if k not in ("rmse8", "rmse32")})


if __name__ == "__main__":
    unittest.main()
