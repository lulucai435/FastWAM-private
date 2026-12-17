"""Pure CPU tests for leakage boundaries, exact budget controls and replay IO."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import budget_selectors as bs
import evaluate as ev


class BudgetSelectorTests(unittest.TestCase):
    def test_nonmonotonic_cost_ranking_and_validation_penalty(self):
        costs = np.asarray([124, 138, 165])
        gains = np.asarray([[.03, .02, .01], [.00, .02, .05], [.01, .04, .02]])
        np.testing.assert_array_equal(bs.choose_actions(gains, costs, 0), [0, 2, 1])
        errors = .06 - gains
        config = bs.tune_penalty(gains, errors, costs, 138)
        choices = bs.choose_actions(gains, costs, config["penalty"])
        self.assertLessEqual(costs[choices].mean(), 138)
        feasible = []
        for penalty in bs.penalty_candidates(gains, costs):
            selected = bs.choose_actions(gains, costs, penalty)
            if costs[selected].mean() <= 138:
                feasible.append(errors[np.arange(3), selected].mean())
        self.assertEqual(config["validation_mean_rmse"], min(feasible))
        # A budget cap never forces needless expensive predictions.
        cheap = np.tile([.04, .03, .02], (4, 1))
        under = bs.tune_penalty(cheap, .05 - cheap, costs, 150)
        self.assertEqual(under["validation_mean_calls"], 124)
        self.assertEqual(under["penalty"], 0)

    def test_oracle_against_bruteforce_and_state_blind_heterogeneity(self):
        costs = np.asarray([124, 138, 165])
        errors = np.asarray([[.01, .03, .05], [.09, .04, .001], [.02, .03, .04], [.08, .04, .002]])
        table = bs.OracleBudgetTable(errors, costs, 4 * 165)
        for budget in (4 * 124, 4 * 138, 4 * 150, 4 * 165):
            choices = table.choose(budget)
            observed = errors[np.arange(4), choices].sum()
            expected = min(errors[np.arange(4), choice].sum() for choice in itertools.product(range(3), repeat=4)
                           if costs[list(choice)].sum() <= budget)
            self.assertAlmostEqual(observed, expected, places=14)
        mixture = bs.optimal_state_blind(errors, costs, 150)
        self.assertLessEqual(mixture["expected_mean_calls"], 150 + 1e-10)
        self.assertAlmostEqual(sum(mixture["probabilities"]), 1)
        self.assertLess(errors[np.arange(4), table.choose(4 * 150)].mean(), mixture["fit_mean_rmse"])

    def test_motion_gate_can_choose_middle_constant_and_three_tiers(self):
        costs = np.asarray([124, 138, 165])
        motion = np.asarray([0.1, 0.2, 0.3])
        errors = np.tile([.08, .01, .04], (3, 1))
        middle = bs.tune_motion_gate(motion, errors, costs, 138)
        np.testing.assert_array_equal(bs.motion_choices([0., 10.], middle, 0, 2), [1, 1])
        # This budget allows exactly the high/middle/low allocation.
        different = np.asarray([[.08, .03, .01], [.08, .01, .03], [.01, .03, .08]])
        gate = bs.tune_motion_gate(motion, different, costs, 150)
        np.testing.assert_array_equal(bs.motion_choices(motion, gate, 0, 2), [2, 1, 0])

    def test_group_cv_and_standardizer(self):
        x = np.asarray([[1, 2, 1, 0], [3, 4, 0, 1], [5, 6, 1, 2], [7, 8, 2, 3], [9, 10, 3, 4], [11, 12, 4, 5]], float)
        y = np.stack([x[:, 0] * .01, -x[:, 1] * .02], axis=1)
        groups = np.asarray(["a", "a", "b", "b", "c", "c"])
        alpha, records = bs.select_alpha_group_cv(x, y, groups)
        for record in records:
            expected = []
            for group in ["a", "b", "c"]:
                hold = groups == group
                model = bs.ridge_fit(x[~hold], y[~hold], record["alpha"])
                np.testing.assert_allclose(model["mean"], x[~hold].mean(0))
                expected.append(np.mean((bs.ridge_predict(model, x[hold]) - y[hold]) ** 2))
            self.assertAlmostEqual(record["task_macro_mse"], np.mean(expected), places=16)
        self.assertIn(alpha, bs.ALPHAS)
        with self.assertRaises(ValueError):
            bs.select_alpha_group_cv(x[:4], y[:4], groups[:4])

    def test_histogram_controls_and_episode_block_bootstrap(self):
        errors = np.asarray([[.1, .02, .03], [.12, .04, .02], [.02, .09, .01], [.03, .08, .015]])
        states = [dict(state_id=str(i), split="test", task_name="A" if i < 2 else "B", episode_index=i // 2) for i in range(4)]
        choices, costs = np.asarray([0, 1, 2, 2]), np.asarray([124, 138, 165])
        result = ev.random_histogram_controls(errors, choices, costs, states, repetitions=30)
        expected_global = errors @ (np.bincount(choices, minlength=3) / 4)
        self.assertAlmostEqual(result["global"]["expected_mean_rmse"], expected_global.mean())
        for row in result.values():
            self.assertEqual(row["fixed_histogram"], [1, 1, 2])
            self.assertEqual(row["fixed_total_calls"], 592)
        boot = ev.paired_bootstrap(np.full(4, -.01), states, repetitions=30)
        np.testing.assert_allclose(boot["exploratory_interval95"], [-.01, -.01])
        self.assertEqual(boot["episodes"], 2)
        drift = ev.summarize(errors, np.full(4, 2), costs, states, 138)
        self.assertEqual(drift["actual_cost_drift"], 27)
        self.assertFalse(drift["actual_cost_within_target"])

    @staticmethod
    def dataset(directory, split_rows):
        directory.mkdir(parents=True)
        rng = np.random.default_rng(44)
        names = ["full", "global50", "cheap", "middle", "middle_other", "expensive", "restore166"]
        costs = np.asarray([300, 165, 124, 138, 138, 165, 166])
        rows = []
        for split, tasks, per_task in split_rows:
            for task in tasks:
                for ep in range(per_task):
                    rows.append(dict(state_id=f"{split}/{task}/{ep}", split=split, task_name=f"task{task}",
                                     task_index=task, episode_index=f"{split}_{ep}", frame_index=0))
        x = rng.normal(size=(len(rows), 2))
        prefix, world = rng.normal(size=(len(rows), 2)), rng.normal(size=(len(rows), 3))
        errors = np.column_stack([np.zeros(len(rows)), np.full(len(rows), .045),
            .04 + .008 * np.tanh(x[:, 0]), .025 - .006 * np.tanh(prefix[:, 0]),
            np.full(len(rows), .05), .018 - .01 * np.tanh(world[:, 0]), np.full(len(rows), .017)])
        arrays = dict(rmse8=errors, rmse32=errors * 1.1, calls=np.tile(costs, (len(rows), 1)),
                      input=x, prefix=prefix, world=world, motion=np.abs(prefix[:, 0]))
        np.savez_compressed(directory / "DATASET.npz", **arrays)
        feature_contract = dict(input=["i0", "i1"], prefix=["p0", "p1"], world=["w0", "w1", "w2"], decision_available=True)
        metadata = dict(schema_version=1, states=rows, candidate_names=names,
            policy_groups={"124": ["cheap"], "138": ["middle", "middle_other"], "165": ["global50", "expensive"]},
            reference_candidate="global50", feature_contract=feature_contract, candidate_source_sha256="fixed-bank",
            arrays_sha256=ev.sha(directory / "DATASET.npz"), dynamic_replay_receipts=[])
        ev.dump(directory / "DATASET.json", metadata)
        return metadata, arrays

    def test_stage_isolation_freezing_and_complete_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            meta, arrays = self.dataset(root / "development", [("train", [0, 1, 2], 3), ("validation", [0, 1, 2], 2)])
            fit = ev.fit_development(root / "development", root / "fit")
            self.assertFalse(fit["test_accessed"])
            self.assertEqual(fit["candidate_names"], ["cheap", "middle", "expensive"])
            train = np.asarray([r["split"] == "train" for r in meta["states"]])
            np.testing.assert_allclose(fit["models"]["input_only"]["mean"], arrays["input"][train].mean(0))
            # Changing ONLY validation features cannot alter trained coefficients,
            # alpha selection or train standardizers (it may alter penalties).
            self.dataset(root / "changed_validation", [("train", [0, 1, 2], 3), ("validation", [0, 1, 2], 2)])
            changed = {key: value.copy() for key, value in arrays.items()}
            for group in ("input", "prefix", "world"):
                changed[group][~train] += 1000
            np.savez_compressed(root / "changed_validation/DATASET.npz", **changed)
            meta2 = dict(meta, arrays_sha256=ev.sha(root / "changed_validation/DATASET.npz"))
            ev.dump(root / "changed_validation/DATASET.json", meta2)
            fit2 = ev.fit_development(root / "changed_validation", root / "fit2")
            self.assertEqual(fit["models"], fit2["models"])
            self.assertEqual(fit["cv"], fit2["cv"])
            test_meta, test_arrays = self.dataset(root / "test", [("test_unseen", [3, 4], 2)])
            with self.assertRaises(ValueError):
                ev.fit_development(root / "test", root / "forbidden")
            receipts = []
            for i, row in enumerate(test_meta["states"]):
                features = {key: test_arrays[key][i] for key in ("input", "prefix", "world", "motion")}
                decisions = [dict(method=method, target=target, arm_name=bs.predict_one(fit, features, method, target))
                             for method in bs.METHODS for target in bs.TARGETS]
                receipts.append(dict(state_id=ev.state_key(row), decisions=decisions,
                    fit_sha256=ev.sha(root / "fit/FIT.json"), fit_receipt_sha256=ev.sha(root / "fit/FIT_COMPLETE.json")))
            test_meta["dynamic_replay_receipts"] = receipts
            ev.dump(root / "test/DATASET.json", test_meta)
            fit_hash = ev.sha(root / "fit/FIT.json")
            result = ev.evaluate_test(root / "test", root / "fit", root / "results")
            self.assertEqual(fit_hash, ev.sha(root / "fit/FIT.json"))
            self.assertTrue(result["dynamic_replay_verified"])
            self.assertEqual(len(result["methods"]), 8)
            self.assertEqual(result["tasks"], 2)
            receipt = ev.read(root / "results/COMPLETE.json")
            for name, digest in receipt["files"].items():
                self.assertEqual(ev.sha(root / "results" / name), digest)
            # No refit/reselection on test; frozen receipts reject tampering.
            with (root / "fit/FIT.json").open("a") as stream:
                stream.write(" ")
            with self.assertRaises(ValueError):
                bs.load_frozen_fit(root / "fit")

    def test_episode_and_input_leakage_rejected(self):
        rows = [dict(state_id="a", split="train", task_name="A", episode_index=7, input_sha256="one"),
                dict(state_id="b", split="validation", task_name="A", episode_index=7, input_sha256="two")]
        with self.assertRaises(ValueError):
            ev.check_states(rows, {"train", "validation"})
        rows[1]["episode_index"] = 8
        rows[1]["input_sha256"] = "one"
        with self.assertRaises(ValueError):
            ev.check_states(rows, {"train", "validation"})

    def test_aggregate_recomputes_metrics_even_after_receipts_rehashed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            root.joinpath("runtime_features.py").write_text("# fixture, never imported\n")
            ev.dump(root / "MANIFEST.json", {"fixture": True})
            np.savez(root / "input.npz", proprio=np.zeros(14))
            row = dict(id=0, split="train", task_index=0, task_name="task0", episode_index=0,
                       frame_index=0, file=str(root / "input.npz"), observation_sha256=ev.sha(root / "input.npz"))
            ev.dump(root / "COHORT.json", {"rows": [row]})
            masks = []
            for count in (300, 165):
                mask = np.ones((10, 30), dtype=bool)
                mask[0] = False
                mask[1, :3] = False
                for step in range(2, 10):
                    mask[step, 0] = False
                for t, l in np.argwhere(mask)[:count - int((~mask).sum())]:
                    mask[t, l] = False
                masks.append(mask)
            bank = dict(arms=[dict(name=name, calls=int((~mask).sum()), mask=mask.tolist())
                              for name, mask in zip(["full", "global50"], masks)],
                        reference_candidate="global50", policy_groups={"165": ["global50"]})
            ev.dump(root / "SCHEDULES.json", bank)
            folder = root / "collected/train/00000"
            folder.mkdir(parents=True)
            actions = np.zeros((2, 32, 14), dtype=np.float32)
            actions[1] = .01
            difference = actions.astype(np.float64)
            features = dict(feature_proprio=np.zeros(14, np.float32), feature_probe19=np.zeros(19, np.float32),
                            feature_coarse_motion=np.zeros(8, np.float32), feature_world960=np.zeros(960, np.float32))
            arrays = dict(arm_names=np.asarray(["full", "global50"]), actions=actions,
                          reference=np.zeros((32, 14), np.float32), calls=np.asarray([300, 165]),
                          per_step_calls=np.asarray([(~mask).sum(1) for mask in masks]), prefix_calls=np.asarray(33),
                          suffix_calls=np.asarray([267, 132]), rmse8=np.sqrt(np.mean(difference[:, :8] ** 2, axis=(1, 2))),
                          rmse32=np.sqrt(np.mean(difference ** 2, axis=(1, 2))), **features)
            np.savez_compressed(folder / "arrays.npz", **arrays)
            import hashlib
            state = dict(input=row, runtime_files={}, prefix_calls=33, dynamic_decisions=[],
                         feature_sha256={key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in features.items()},
                         decision_cutoff=dict(step=1, layer=2, zero_based=True, executed_blocks=33),
                         decisions_before_error_computation=True)
            ev.dump(folder / "STATE.json", state)
            receipt = dict(phase="development", input_sha256=row["observation_sha256"],
                manifest_sha256=ev.sha(root / "MANIFEST.json"), cohort_sha256=ev.sha(root / "COHORT.json"),
                schedules_sha256=ev.sha(root / "SCHEDULES.json"), runtime_features_sha256=ev.sha(root / "runtime_features.py"),
                files={name: ev.sha(folder / name) for name in ("arrays.npz", "STATE.json")})
            ev.dump(folder / "COMPLETE.json", receipt)
            ev.aggregate(root, ["train"], root / "good")
            arrays["rmse8"][1] += .5
            np.savez_compressed(folder / "arrays.npz", **arrays)
            receipt["files"]["arrays.npz"] = ev.sha(folder / "arrays.npz")
            ev.dump(folder / "COMPLETE.json", receipt)
            with self.assertRaisesRegex(ValueError, "Saved metric"):
                ev.aggregate(root, ["train"], root / "bad")
if __name__ == "__main__":
    unittest.main()
