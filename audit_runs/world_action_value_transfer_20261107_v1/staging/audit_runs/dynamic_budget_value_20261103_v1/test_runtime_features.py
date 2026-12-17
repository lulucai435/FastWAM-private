"""CPU tests of actual split operations, causal features, and collection gates."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import collect


class CollectionContract(unittest.TestCase):
    def test_development_never_opens_test_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            observation = root / 'train.npz'
            observation.write_bytes(b'input fixture')
            row = dict(id=0, split='train', task_index=93, episode_index=17, frame_index=8,
                       file=str(observation), observation_sha256=collect.sha(observation), evaluation_role='screen')
            unseen = dict(row, id=1, split='test_unseen', file=str(root / 'missing_test_input.npz'))
            cohort = root / 'COHORT.json'
            cohort.write_text(json.dumps(dict(rows=[row, unseen])))
            self.assertEqual(collect.load_rows(cohort, 'development'), [row])
            with self.assertRaises(FileNotFoundError):
                collect.load_rows(cohort, 'test_unseen')

    def test_test_phase_accepts_both_split_labels_without_loading_train(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            observation = root / 'heldout.npz'
            observation.write_bytes(b'input fixture')
            row = dict(id=1, split='test', task_index=93, episode_index=17, frame_index=8,
                       file=str(observation), observation_sha256=collect.sha(observation), evaluation_role='screen')
            alias = dict(row, id=2, split='test_unseen')
            training = dict(row, id=0, split='train', file=str(root / 'missing_train_input.npz'))
            cohort = root / 'COHORT.json'
            cohort.write_text(json.dumps(dict(rows=[training, row, alias])))
            self.assertEqual(collect.load_rows(cohort, 'test_unseen'), [row, alias])

    def test_alias_is_explicit_and_never_changes_observation_identity(self):
        row = dict(id=42, archive_id=18, task_index=93, archive_task_index=2,
                   episode_index=2001, frame_index=16, observation_sha256='unchanged')
        seen = []
        def archive(alias, spec):
            seen.append(alias)
            return np.zeros((3, 32, 14), dtype=np.float32), 'receipt'
        with patch.object(collect.prior.prior, 'archive_actions', archive):
            _, digest, aliases = collect.archive_actions(row, {})
        self.assertEqual(digest, 'receipt')
        self.assertEqual(aliases, {'id': {'current':42, 'archived':18},
                                   'task_index': {'current':93, 'archived':2}})
        self.assertEqual(seen[0]['episode_index'], row['episode_index'])
        self.assertEqual(seen[0]['frame_index'], row['frame_index'])
        self.assertEqual(seen[0]['observation_sha256'], row['observation_sha256'])
        self.assertEqual(row['task_index'], 93)

    def test_eight_decisions_receive_only_available_features(self):
        features = dict(input=np.zeros(14), prefix=np.zeros(27), world=np.zeros(960), motion=0.)
        calls = []
        fake = types.ModuleType('budget_selectors')
        def predict(fit, values, method, target):
            self.assertEqual(set(values), {'input', 'prefix', 'world', 'motion'})
            self.assertIs(values, features)
            calls.append((method, target))
            return 'chosen'
        fake.predict_one = predict
        with patch.dict(sys.modules, {'budget_selectors':fake}):
            decisions = collect.make_decisions({'frozen':True}, features, {'chosen':{'calls':165}})
            self.assertEqual(len(decisions), 8)
            self.assertEqual(set(calls), {(m,t) for m in collect.METHODS for t in collect.TARGETS})
            with self.assertRaises(AssertionError):
                collect.make_decisions({'frozen':True}, features, {'chosen':{'calls':166}})


class CausalSplitRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(collect.BASE))
        import torch
        import runtime_features
        cls.torch, cls.features = torch, runtime_features
        torch.set_num_threads(1)

    def make_model_and_args(self):
        torch = self.torch
        executed = []
        class Expert:
            blocks = list(range(30))
            def prepare(self, action_tokens, timestep, **kwargs):
                x = action_tokens.repeat(1, 1, 4)
                return x, None, timestep, None, None, None
            def post(self, x):
                return x[..., :14] / 20
        class Mot:
            num_layers, num_heads = 30, 1
            def _build_expert_attention_io(self, x, block, **kwargs):
                return x, x, x, x, block, None, None, None, None
            def _apply_expert_post_block_tensor(self, residual_x, gate_msa, **kwargs):
                executed.append(gate_msa)
                return residual_x * .99609375 + (gate_msa + 1) * .0005
        class Scheduler:
            num_train_timesteps = 1000
            def step(self, pred, delta, latents):
                return latents - pred * delta
        model = types.SimpleNamespace(action_expert=Expert(), mot=Mot(),
            infer_action_scheduler=Scheduler(), device=torch.device('cpu'))
        latents = torch.linspace(-1, 1, 32 * 14).reshape(1, 32, 14).to(torch.bfloat16)
        kv = [torch.linspace(-1, 1, 8 * 56).reshape(1, 8, 56).to(torch.bfloat16) + i / 50 for i in range(30)]
        args = (latents, None, None, kv, [v * .5 for v in kv], torch.ones(1, dtype=torch.bool),
                torch.linspace(1000, 100, 10).to(torch.bfloat16), torch.ones(10).to(torch.bfloat16) * .1)
        return model, args, executed

    def fake_flash(self):
        module = types.ModuleType('fastwam.models.wan22.mot')
        module.flash_attention = lambda **kwargs: kwargs['q']
        return patch.dict(sys.modules, {'fastwam.models.wan22.mot':module})

    def test_split_matches_fixed_path_and_counts_real_executions(self):
        torch, f = self.torch, self.features
        model, args, executed = self.make_model_and_args()
        bank = collect.load_arms(collect.ROOT / 'SCHEDULES.json')
        names = ('full', 'global50', 'qfixed_weighted_b138', 'qfixed_weighted_b124', 'g50_restore1_plain')
        selected = [a for a in bank if a['name'] in names]
        self.assertEqual(len(selected), 5)
        with self.fake_flash():
            segments = f.FeatureSegments(model)
            initial = args[0].clone()
            prefix = segments.prefix(*args, proprio=np.zeros(14, dtype=np.float32))
            self.assertEqual(len(executed), 33)
            self.assertEqual(prefix.counter.calls, 33)
            self.assertEqual([v.shape for v in prefix.features.values()], [torch.Size([14]), torch.Size([19]), torch.Size([8]), torch.Size([960])])
            frozen_features = f.feature_arrays(prefix)
            for arm in selected:
                before = len(executed)
                resumed, calls, step_calls = segments.continue_from(prefix, arm['mask'], *args[1:])
                self.assertEqual(len(executed) - before, arm['calls'] - 33)
                self.assertEqual(calls, arm['calls'])
                self.assertEqual(sum(step_calls), calls)
                fixed, fixed_calls, fixed_steps = collect.run_independent(model, args, arm['mask'])
                np.testing.assert_array_equal(collect.array(resumed)[0], fixed)
                self.assertEqual((calls, step_calls), (fixed_calls, fixed_steps))
                self.assertTrue(torch.equal(args[0], initial))
            for name, values in frozen_features.items():
                np.testing.assert_array_equal(values, f.feature_arrays(prefix)[name])
            selected_features = f.selector_features(frozen_features)
            self.assertEqual(selected_features['prefix'].shape, (27,))
            self.assertEqual(selected_features['motion'], float(frozen_features['feature_coarse_motion'][0]))

    def test_first_clean_and_motion_are_causal_and_defined(self):
        torch, f = self.torch, self.features
        clean = torch.zeros(1, 32, 14)
        clean[0, :8, :] = torch.arange(8).reshape(8, 1)
        expected = torch.tensor([1., 7., 7., 5.25 ** .5, 7., 7., 7., 7.])
        torch.testing.assert_close(f.coarse_motion(clean), expected)
        altered = clean.clone()
        altered[:, 8:] = 1e6
        torch.testing.assert_close(f.coarse_motion(altered), expected)
        model, args, _ = self.make_model_and_args()
        with self.fake_flash():
            segments = f.FeatureSegments(model)
            prefix = segments.prefix(*args, proprio=np.zeros(14, dtype=np.float32))
            counter = f.ExecutionCounter([[False] * 30 for _ in range(10)])
            segments.active_counter, segments.current_step = counter, 0
            pred, *_ = segments.first(*args[:6], args[6][0].unsqueeze(0))
            expected_clean = args[0].float() - args[6][0].float() / 1000 * pred.float()
            self.assertTrue(torch.equal(prefix.coarse_clean0, expected_clean))

    def test_world_compression_matches_frozen_indicator_function(self):
        f = self.features
        _, args, _ = self.make_model_and_args()
        source = collect.ROOT.parent / 'budget_indicators_20261028_v1/signals.py'
        spec = importlib.util.spec_from_file_location('_frozen_world_signal_test', source)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'online_runtime':f.frozen}):
            spec.loader.exec_module(module)
        self.torch.testing.assert_close(f.world_signal(args[3], args[4]), module.world_signal(args[3], args[4]), rtol=0, atol=0)

    def test_counter_rejects_wrong_continuation_start_or_prefix(self):
        f = self.features
        counter = f.ExecutionCounter([[False] * 30 for _ in range(10)])
        with self.assertRaises(AssertionError):
            counter.finish_prefix()
        with self.assertRaises(AssertionError):
            counter(1, 3, None, None, None, False)
        for visit in range(33):
            counter(*divmod(visit, 30), None, None, None, False)
        counter.finish_prefix()
        resumed = f.ExecutionCounter([[False] * 30 for _ in range(10)], counter)
        with self.assertRaises(AssertionError):
            resumed(0, 0, None, None, None, False)


if __name__ == '__main__':
    unittest.main()
