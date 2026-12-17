"""CPU checks for repaired schedule identity, paired replay, and resume rejection."""
import ast
import hashlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import run_common as common
import sr_adapter as adapter


class RepairTests(unittest.TestCase):
    def test_frozen_arms_are_exact_declared_changes(self):
        bank = {arm['name']: arm for arm in common.read(common.CLIFF / 'SCHEDULES.json')['arms']}
        old = np.array(bank['global60']['mask'])
        for method, calls in [('restore1_cg', 139), ('exchange1_cg', 138)]:
            mask = np.array(common.fixed_schedule(method))
            self.assertEqual(int((~mask).sum()), calls)
            self.assertEqual(common.mask_hash(mask.tolist()), bank[common.fixed_budget(method)]['mask_sha256'])
            expected = old.copy()
            expected[9, 2] = False
            if method == 'exchange1_cg':
                expected[4, 29] = True
            np.testing.assert_array_equal(mask, expected)
            self.assertIsInstance(common.fixed_budget(method), str)

    def test_unknown_method_and_old_nominal_bank_rejected(self):
        with self.assertRaises(AssertionError):
            common.fixed_budget('global60_cg')
        with self.assertRaises(KeyError):
            common.fixed_schedule('restore1_cg', {'60': {'mask': [[False] * 30] * 10}})

    def test_actual_call_counter_and_order(self):
        for method in common.METHODS:
            mask = common.fixed_schedule(method)
            counter = adapter.CallCounter(mask)
            for step in range(10):
                for layer in range(30):
                    counter(step, layer, None, None, None, mask[step][layer])
            self.assertEqual(counter.finish(), common.CALLS[method])
            with self.assertRaises(AssertionError):
                adapter.CallCounter(mask)(0, 1, None, None, None, mask[0][1])

    def test_backend_tolerance_gate_is_explicit_and_finite(self):
        base = torch.zeros(32, 14)
        metrics = adapter.consistency_metrics(base + .001, base)
        self.assertAlmostEqual(metrics['rmse_all32'], .001, places=6)
        with self.assertRaises(AssertionError):
            adapter.consistency_metrics(base + .03, base)
        with self.assertRaises(AssertionError):
            adapter.consistency_metrics(base + float('nan'), base)

    def test_actual_evaluator_pair_replay_and_continuation(self):
        source = (common.GLOBAL60 / 'robotwin_root/script/eval_policy.py').read_text()
        node = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'eval_policy')

        class Env:
            def __init__(self):
                self.setups = []
                self.perturb = False
            def setup_demo(self, now_ep_num, seed, is_test, **kwargs):
                self.seed = seed
                self.setups.append(seed)
                self.plan_success = True
                self.eval_success = False
                self.take_action_cnt = 0
                self.step_lim = 2
                self.eval_video_path = None
                self.render_freq = 0
                self.scene = types.SimpleNamespace(get_all_actors=lambda: [])
            def play_once(self):
                raise AssertionError('Repair methods must never generate expert admission')
            def check_success(self):
                return True
            def close_env(self, **kwargs):
                pass
            def set_instruction(self, instruction):
                self.instruction = instruction
            def get_obs(self):
                value = self.seed % 255 + int(self.perturb)
                return {'observation': {key: {'rgb': np.full((2, 2, 3), value, dtype=np.uint8)}
                        for key in ('head_camera', 'left_camera', 'right_camera')},
                        'joint_action': {'vector': np.zeros(14)}}

        class Policy:
            def __init__(self, runtime_files):
                self.planning_calls = 0
                self._sr_runtime_files = runtime_files

        def reset(model):
            model.planning_calls = 0

        def step(env, model, observation):
            model.planning_calls += 1
            env.take_action_cnt += 1
            env.eval_success = env.seed % 2 == 0
            identity = common.schedule_metadata(os.environ['SR_METHOD'])
            gate_path = Path(os.environ['SR_OUTPUT']) / 'gate.json'
            common.write(gate_path, dict(passed=True, **identity))
            model._sr_plans.append(dict(**identity, wall_ms=1., warmup_ms=0.,
                                       planning_index=model.planning_calls-1,
                                       warmup_gate_path=str(gate_path), warmup_gate_sha256=common.sha(gate_path)))
            video = Path(os.environ['SR_OUTPUT']) / f'episode{model._sr_episode}_randomized-false_success-{str(env.eval_success).lower()}.mp4'
            video.write_bytes(b'synthetic-video')

        namespace = dict(np=np, os=os, Path=Path, UnStableError=type('UnStableError', (Exception,), {}),
                         eval_function_decorator=lambda policy, function: step if function == 'eval' else reset)
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual-repair-evaluator>', 'exec'), namespace)
        args = dict(task_name='fake', policy_name='fastwam_policy', render_freq=0, clear_cache_freq=5,
                    task_config='demo_clean', ckpt_setting='test')
        scene_state = types.SimpleNamespace(restore_native_state=lambda task, env, info: {})
        with tempfile.TemporaryDirectory(prefix='repair-sr-test-') as temporary:
            root, parent = Path(temporary) / 'repair', Path(temporary) / 'parent'
            with patch.object(common, 'ROOT', root), patch.object(adapter, 'ROOT', root), \
                 patch.object(common, 'PARENT', parent), patch.object(adapter, 'PARENT', parent), \
                 patch.dict(sys.modules, {'scene_state': scene_state}), patch.dict(os.environ, {}):
                common.write(root / 'MANIFEST.json', {'test': True})
                common.write(parent / 'MANIFEST.json', {'test_parent': True})
                common.write(root / 'runtime.json', {'test_runtime': True})
                runtime_files = {str(root / 'runtime.json'): common.sha(root / 'runtime.json')}
                pair_hashes = []
                for index in range(2):
                    env = Env()
                    env.setup_demo(index, 4300000 + index, True)
                    observation = env.get_obs()
                    arrays = {key: observation['observation'][key]['rgb']
                              for key in ('head_camera', 'left_camera', 'right_camera')}
                    arrays['proprio'] = observation['joint_action']['vector']
                    hashes = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                              for key, value in arrays.items()}
                    common.write(common.pair_path('fake', index), dict(
                        manifest_sha256=common.sha(parent / 'MANIFEST.json'), episode_id=index,
                        scene_seed=4300000+index, instruction='test instruction', episode_info={},
                        setup_rng=adapter.capture_rng(), rollout_rng=adapter.capture_rng(), hashes=hashes, actors=[]))
                    pair_hashes.append(common.sha(common.pair_path('fake', index)))
                for method in common.METHODS:
                    out = root / 'runs/fake' / method
                    out.mkdir(parents=True)
                    os.environ.update(SR_METHOD=method, SR_TASK='fake', SR_OUTPUT=str(out))
                    env = Env()
                    _, successes = namespace['eval_policy']('fake', env, dict(args), Policy(runtime_files),
                                                             4300000, test_num=2, instruction_type='unseen')
                    self.assertEqual(successes, 1)
                    rows = [common.load_episode('fake', method, index) for index in range(2)]
                    self.assertEqual([row['pair_sha256'] for row in rows], pair_hashes)
                    self.assertEqual([row['steps'] for row in rows], [1, 2])
                    env = Env()
                    namespace['eval_policy']('fake', env, dict(args), Policy(runtime_files),
                                             4300000, test_num=2, instruction_type='unseen')
                    self.assertFalse(env.setups)
                    # Resume refuses a plan that masquerades as the old nominal G60.
                    path = common.episode_path('fake', method, 0)
                    row = common.read(path)
                    row['plans'][0]['budget'] = 60
                    common.write(path, row)
                    with self.assertRaises(AssertionError):
                        common.load_episode('fake', method, 0)
                    row['plans'][0]['budget'] = common.fixed_budget(method)
                    common.write(path, row)
                method = common.METHODS[-1]
                common.episode_path('fake', method, 1).unlink()
                env = Env()
                env.perturb = True
                with self.assertRaisesRegex(AssertionError, 'observation mismatch'):
                    namespace['eval_policy']('fake', env, dict(args), Policy(runtime_files),
                                             4300000, test_num=2, instruction_type='unseen')
                env = Env()
                namespace['eval_policy']('fake', env, dict(args), Policy(runtime_files),
                                         4300000, test_num=2, instruction_type='unseen')
                self.assertEqual(env.setups, [4300001])
                self.assertEqual(common.load_episode('fake', method, 1)['pair_sha256'], pair_hashes[1])
                with self.assertRaisesRegex(AssertionError, 'Missing canonical scene'):
                    adapter.load_pair(2)
                common.write(root / 'runtime.json', {'tampered_runtime': True})
                with self.assertRaises(AssertionError):
                    common.load_episode('fake', method, 1)
                self.assertEqual([common.sha(common.pair_path('fake', i)) for i in range(2)], pair_hashes)


if __name__ == '__main__':
    unittest.main(verbosity=2)
