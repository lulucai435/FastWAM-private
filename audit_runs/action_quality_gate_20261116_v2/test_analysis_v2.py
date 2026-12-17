"""Synthetic correctness tests only; never tune against saved outcomes."""
import copy
import hashlib
import unittest

import analyze_v2 as a
import numpy as np


def fixture():
    rng = np.random.default_rng(314159)
    rows = [dict(state_id=f"pair{i}", group=f"g{i//2}", index=i, task="toy", scene=i//2,
                 low_success=bool(i % 2), high_success=not bool(i % 2), delta_sr=1 if i % 2 == 0 else -1)
            for i in range(8)]
    ordinary = [dict(state_id="ordinary0", group="g0", low_success=True),
                dict(state_id="ordinary1", group="g4", low_success=False)]
    low = {name: rng.normal(size=(8, dims)) for name, dims in (("state", 5), ("action", 112), ("prefix", 9), ("world", 13))}
    delta = {key: value.copy() for key, value in low.items()}
    delta["action"] = rng.normal(size=(8, 112)) * 1e-3
    supplement = {name: rng.normal(size=(2, values.shape[1])) for name, values in low.items()}
    return dict(rows=rows, ordinary=ordinary, low=low, delta=delta, supplement=supplement)


class AnalysisTests(unittest.TestCase):
    def test_full_coordinate_scaler_and_gram_rank(self):
        rng = np.random.default_rng(1)
        values = rng.normal(size=(20, 12))
        scaler = a.FullScaler().fit(values)
        self.assertEqual(scaler.transform(values).shape, (20, 12))
        model = a.KernelLogistic().fit(scaler.kernel(values, values), np.arange(20) % 2,
                                      [f"g{i}" for i in range(20)])
        self.assertEqual(model.fit_info["gram_rank"], 12)

    def test_tiny_candidate_differences_not_suppressed_by_between_state_scale(self):
        rng = np.random.default_rng(2)
        delta = rng.normal(size=(5, 112)) * 1e-4
        scaler = a.FullScaler().fit(delta, difference=True)
        np.testing.assert_allclose(np.mean(scaler.transform(delta) ** 2, 0), 1., atol=1e-12)
        np.testing.assert_array_equal(scaler.mean, np.zeros(112))

    def test_exact_kernel_matches_explicit_full_interactions(self):
        data = fixture()["low"]
        for family in a.FAMILIES:
            for ranking in (False, True):
                kernel = a.FullKernel().fit(data, family, ranking=ranking)
                context = np.concatenate([kernel.scalers[name].transform(data[name]) /
                    np.sqrt(max(1, kernel.scalers[name].active.sum()) * len(kernel.names)) for name in kernel.names], 1)
                action = kernel.scalers["action"].transform(data["action"])
                action /= np.sqrt(max(1, action.shape[1]))
                interaction = (context[:, :, None] * action[:, None, :]).reshape(len(action), -1)
                explicit = np.concatenate((action, interaction), 1) / np.sqrt(2) if ranking else np.concatenate((action, context, interaction), 1) / np.sqrt(3)
                np.testing.assert_allclose(kernel.transform(data), explicit @ explicit.T, atol=1e-12)

    def test_swap_candidates_reverses_pair_score(self):
        data = fixture()
        first = a.fit_fold(data, "g0", "world_action")
        swapped = copy.deepcopy(data)
        swapped["delta"]["action"][:2] *= -1
        second = a.fit_fold(swapped, "g0", "world_action")
        np.testing.assert_allclose(first[4] + second[4], 1., atol=1e-12)
        np.testing.assert_allclose(first[2], second[2], atol=1e-12)

    def test_heldout_scene_excluded_from_both_candidate_sources(self):
        result = a.fit_fold(fixture(), "g0", "world_action")
        info = result[-1]
        self.assertNotIn("g0", info["training_groups"])
        self.assertEqual(info["test_pair_state_indices"], [0, 1])
        self.assertEqual(info["test_supplement_indices"], [0])
        self.assertNotIn(0, info["acquisition_training_supplement_indices"])
        self.assertNotIn("g0", info["ranking_training_groups"])

    def test_heldout_labels_cannot_change_prediction(self):
        data = fixture()
        first = a.fit_fold(data, "g0", "world_action")
        mutated = copy.deepcopy(data)
        for row in mutated["rows"] + mutated["ordinary"]:
            if row["group"] == "g0":
                row["low_success"] = not row["low_success"]
                if "high_success" in row:
                    row["high_success"] = not row["high_success"]
        second = a.fit_fold(mutated, "g0", "world_action")
        for index in (2, 3, 4):
            np.testing.assert_allclose(first[index], second[index], atol=1e-12)

    def test_high_actions_and_high_labels_never_enter_acquisition(self):
        data = fixture()
        first = a.fit_fold(data, "g0", "world_action")
        mutated = copy.deepcopy(data)
        mutated["delta"]["action"] = np.random.default_rng(3).normal(size=(8, 112)) * 100
        for row in mutated["rows"]:
            row["high_success"] = not row["high_success"]
        second = a.fit_fold(mutated, "g0", "world_action")
        np.testing.assert_allclose(first[2], second[2], atol=1e-12)
        np.testing.assert_allclose(first[3], second[3], atol=1e-12)

    def test_heldout_supplement_features_cannot_change_paired_prediction(self):
        data = fixture()
        first = a.fit_fold(data, "g0", "world_action")
        mutated = copy.deepcopy(data)
        for values in mutated["supplement"].values():
            values[0] *= 1e6
        second = a.fit_fold(mutated, "g0", "world_action")
        np.testing.assert_allclose(first[2], second[2], atol=1e-12)
        self.assertEqual(first[-1]["acquisition"]["preprocessing"], second[-1]["acquisition"]["preprocessing"])

    def test_ordinary_candidates_do_not_enter_rank_training(self):
        data = fixture()
        first = a.fit_fold(data, "g0", "world_action")
        mutated = copy.deepcopy(data)
        for row in mutated["ordinary"]:
            row["low_success"] = not row["low_success"]
        for values in mutated["supplement"].values():
            values *= 1e6
        second = a.fit_fold(mutated, "g0", "world_action")
        np.testing.assert_allclose(first[4], second[4], atol=1e-12)

    def test_ranking_excludes_equal_outcome_pairs_and_falls_back_to_ties(self):
        data = fixture()
        for row in data["rows"]:
            row["high_success"] = row["low_success"]
        result = a.fit_fold(data, "g0", "phase_action")
        self.assertEqual(result[-1]["ranking_training_state_indices"], [])
        np.testing.assert_array_equal(result[4], [.5, .5])

    def test_unpaid_high_preference_never_selects_high(self):
        acquired, selected = a.decisions([.9, .1, .1, .5], [np.nan, .9, .1, .99])
        np.testing.assert_array_equal(acquired, [False, True, True, False])
        np.testing.assert_array_equal(selected, [False, True, False, False])
        np.testing.assert_array_equal(97 + 135 * acquired.astype(int), [97, 232, 232, 97])

    def test_actual_source_action_binding_rejects_replay_substitution(self):
        action = np.zeros((32, 14), dtype=np.float32)
        row = dict(state_id="toy", low=dict(action_sha256=hashlib.sha256(action.tobytes()).hexdigest()))
        arrays = dict(source_action97=action, replay_action97=np.ones_like(action))
        np.testing.assert_array_equal(a.source_action(arrays, row), np.zeros(112))
        arrays["source_action97"] = arrays["replay_action97"]
        with self.assertRaises(ValueError):
            a.source_action(arrays, row)

    def test_predeclared_rollout_candidate_priority_and_dataset_restriction(self):
        models = {family: dict(retrospective_functional_and_block_screen=True) for family in a.FAMILIES}
        self.assertEqual(a.choose_rollout_candidate(models, "augmented")["selected_family"], "world_action")
        models["world_action"]["retrospective_functional_and_block_screen"] = False
        self.assertEqual(a.choose_rollout_candidate(models, "augmented")["selected_family"], "prefix_action")
        self.assertIsNone(a.choose_rollout_candidate(models, "paired_only")["selected_family"])

    def test_complete_out_of_fold_predictions(self):
        q, p, supplement, folds = a.cross_validate(fixture(), "phase_action")
        self.assertEqual(len(folds), 5)
        self.assertEqual(q.shape, (8,))
        self.assertEqual(p.shape, (8,))
        self.assertEqual(supplement.shape, (2,))
        self.assertTrue(np.isfinite(q).all() and np.isfinite(p).all() and np.isfinite(supplement).all())


if __name__ == "__main__":
    unittest.main()
