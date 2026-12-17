"""CPU protocol tests. Synthetic inputs are never experiment results."""
import unittest
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

from common import HERE, COLLECTION_SOURCE, ASSETS, SUITES, module, read, relative_l2, save, sha, replay_config
from analyze import collect_scores, describe, distribution, summarize, render
from pipeline import collection_command


class HeldoutTests(unittest.TestCase):
    def test_cohort_disjoint(self):
        c = read(HERE / 'COHORT.json')
        expected = {(s, t) for s in SUITES for t in range(3, 10)}
        self.assertEqual({(r['suite'], r['task']) for r in c['tasks']}, expected)
        self.assertEqual(len(c['tasks']), 28)
        self.assertEqual(c['episodes'], 84)
        self.assertFalse(expected.intersection(map(tuple, c['development_tasks'])))
        self.assertTrue(all(r['initial_state_indices'] == [0, 1, 2] for r in c['tasks']))

    def test_only_collection_task_file_changes(self):
        old = module('test_original_pipeline', COLLECTION_SOURCE / 'experiments/libero/run_future_prior_pipeline.py')
        output = Path('/tmp/heldout-test-no-execution')
        baseline = old.manager_command(COLLECTION_SOURCE, ASSETS, output, 'full')
        candidate = collection_command(output)
        differences = [(a, b) for a, b in zip(baseline, candidate) if a != b]
        self.assertEqual(len(candidate), len(baseline))
        self.assertEqual(len(differences), 1)
        self.assertTrue(differences[0][0].startswith('MULTIRUN.task_file='))
        self.assertEqual(differences[0][1], f'MULTIRUN.task_file={HERE / "tasks.csv"}')
        for setting in ['EVALUATION.replan_steps=16', 'EVALUATION.num_inference_steps=10',
                        'EVALUATION.num_trials=3', 'seed=42', 'MULTIRUN.num_gpus=1']:
            self.assertIn(setting, candidate)

    def test_original_labels_float32(self):
        tail = module('test_original_labels', COLLECTION_SOURCE / 'experiments/libero/audit_future_prior_inputs.py').tail_errors
        rng = np.random.default_rng(431)
        a, b = rng.normal(size=(2, 32, 7)).astype(np.float32)
        delta = a[16:] - b[:16]
        self.assertEqual(tail(a, b, 16), (float(np.sqrt(np.mean(delta[:4] ** 2))),
                                        float(np.sqrt(np.mean(delta ** 2)))))

    def test_saved_config_without_hydra_now_resolver(self):
        from omegaconf import OmegaConf
        from omegaconf.errors import UnsupportedInterpolationType
        path = Path('/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_v1/collection/manager_config.yaml')
        OmegaConf.clear_resolver('now')
        original = OmegaConf.load(path)
        with self.assertRaises(UnsupportedInterpolationType):
            OmegaConf.to_yaml(original, resolve=True)
        cfg = replay_config(path, '/tmp/heldout-replay-config-test')
        self.assertEqual(cfg.output_dir, '/tmp/heldout-replay-config-test')
        self.assertEqual(cfg.EVALUATION.output_dir, '/tmp/heldout-replay-config-test')
        self.assertFalse(cfg.FUTURE_PRIOR.enabled)
        self.assertNotIn('${', OmegaConf.to_yaml(cfg, resolve=True))
        for component in ('model', 'data'):
            self.assertEqual(OmegaConf.to_container(cfg[component], resolve=True),
                             OmegaConf.to_container(original[component], resolve=True))
        for key, value in original.EVALUATION.items():
            if key != 'output_dir':
                self.assertEqual(cfg.EVALUATION[key], value)

    def test_hydra_resolves_original_collection(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = ':'.join(map(str, [COLLECTION_SOURCE, COLLECTION_SOURCE / 'src']))
        command = collection_command(Path('/tmp/heldout-test-no-execution')) + ['--cfg', 'job', '--resolve']
        result = subprocess.run(command, cwd=COLLECTION_SOURCE, env=env, text=True,
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        import yaml
        cfg = yaml.safe_load(result.stdout)
        self.assertEqual(cfg['EVALUATION']['num_trials'], 3)
        self.assertEqual(cfg['EVALUATION']['replan_steps'], 16)
        self.assertEqual(cfg['EVALUATION']['num_inference_steps'], 10)
        self.assertEqual(cfg['MULTIRUN']['task_file'], str(HERE / 'tasks.csv'))
        self.assertEqual(cfg['data']['train']['video_size'], [224, 448])

    def test_relative_l2_and_scalar_aggregation(self):
        target = np.ones((98, 3072))
        self.assertEqual(relative_l2(target * 2, target), 1.)
        self.assertEqual(relative_l2(target, target * 2), .5)
        futures = [target * factor for factor in (0, 2, 0, 2)]
        self.assertEqual(np.mean([relative_l2(f, target) for f in futures]), 1.)
        self.assertEqual(relative_l2(np.mean(futures, axis=0), target), 0.)
        with self.assertRaises(AssertionError):
            relative_l2(np.ones((97, 3072)), target)
        with self.assertRaises(AssertionError):
            relative_l2(target * np.nan, target)

    def test_statistics_ties_and_threshold(self):
        x = np.array([1., 1., 2., 3., 3., 4.])
        k4 = np.array([.01, .1, .2, .04, .3, .1])
        result = describe(x, k4, k4[::-1], np.array(['a'] * 3 + ['b'] * 3))
        self.assertEqual(result['reliable'], 2)  # strict < .1
        self.assertEqual(result['stale'], 4)
        self.assertIsNotNone(result['rho_k4'])
        self.assertIsNotNone(result['reliable_auroc'])

    def test_empty_constant_and_single_class(self):
        empty = describe([], [], [], [])
        self.assertIsNone(empty['rho_k4'])
        self.assertIsNone(empty['reliable_fraction'])
        self.assertEqual(empty['rho_undefined_reason'], 'no_transitions')
        one_class = describe([1., 2., 3.], [.01, .02, .03], [.01, .02, .03], ['a'] * 3)
        self.assertIsNone(one_class['reliable_auroc'])
        constant = describe([1., 1., 1.], [.01, .2, .3], [.01, .2, .3], ['a'] * 3)
        self.assertIsNone(constant['rho_k4'])
        self.assertAlmostEqual(constant['reliable_auroc'], .5)
        self.assertIsNone(describe([1., 2.], [.1, .2], [.1, .2], ['a'] * 2)['rho_k4'])

    def test_signs_quartiles(self):
        result = distribution([dict(rho=x) for x in [-.5, 0., .25, .5, None]], 'rho')
        self.assertEqual([result[k] for k in ('positive', 'negative', 'zero', 'undefined')], [2, 1, 1, 1])
        self.assertEqual(result['positive_fraction_all'], .4)
        self.assertEqual(result['positive_fraction_defined'], .5)
        self.assertEqual(result['median'], .125)
        self.assertEqual((result['q1'], result['q3']), (-.125, .3125))

    def test_all_28_tasks_retained_without_transitions(self):
        cohort = read(HERE / 'COHORT.json')
        cat = dict(episodes=[dict(key=[r['suite'], r['task'], e], success=False)
            for r in cohort['tasks'] for e in range(3)], transitions=[])
        summary = summarize(cat, np.empty((0, 4)), cohort)
        self.assertEqual(summary['episodes'], 84)
        self.assertEqual(len(summary['per_task']), 28)
        self.assertEqual(summary['task_k4_distribution']['undefined'], 28)
        self.assertIsNone(summary['task_k4_distribution']['median'])
        self.assertTrue(all(r['episodes'] == 3 for r in summary['per_task']))
        draft = render(dict(heldout=summary, development=summary))
        self.assertIn('PENDING SCIENTIFIC REVIEW', draft)
        self.assertEqual(sum(line.startswith('| libero_') for line in draft.splitlines()), 28)

    def test_archive_to_fixed_score_and_original_label(self):
        # Synthetic archive only: this does NOT claim model/runtime verification.
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix='heldout-synthetic-') as folder:
            root = Path(folder)
            (root / 'features').mkdir()
            states, inventory = [], []
            for index in range(2):
                plan = root / f'plan{index}.npz'
                np.savez_compressed(plan, normalized_action=np.full((32, 7), index * .125, dtype=np.float32))
                key = ['libero_10', 3, 0, index]
                states.append(dict(id=index, key=key, file=str(plan), sha256=sha(plan),
                    has_next=index == 0, has_previous=index == 1, env_step=index * 16))
                seeds = [71, 72, 73, 74] if index == 0 else []
                payload = dict(key=key, layer=19, feature='V', current_seed=71, future_seeds=seeds,
                    current=torch.ones((98, 3072), dtype=torch.bfloat16),
                    future=torch.full((len(seeds), 98, 3072), 2., dtype=torch.bfloat16))
                path = root / 'features' / f'state{index:05d}.pt'
                torch.save(payload, path)
                trace = dict(prefill=[dict(tokens=294, current_tokens=98,
                    current_cannot_see_future=True, future_can_see_all=True)],
                    action=[dict(mask_shape=[32, 130], key_shapes=[[1, 98, 3072]] * 30,
                        value_shapes=[[1, 98, 3072]] * 30) for _ in range(10)])
                calls = [dict(seed=s, trace=trace, global_rng_unchanged=True,
                    sampling_equal_collection=True, latent_equal_collection=True,
                    current_l19_V_equal_seed71=True) for s in (seeds or [71])]
                inventory.append(dict(id=index, key=key, source_sha256=sha(plan),
                                      file=path.name, sha256=sha(path), calls=calls))
            cat = dict(states=states, seeds=[71, 72, 73, 74], transitions=[dict(
                previous_state=0, current_state=1, key=states[1]['key'], k4_rmse=.125, full16_rmse=.125)])
            save(root / 'INPUTS.json', cat)
            save(root / 'features/runtime.json', dict(synthetic=True))
            complete = dict(states=inventory, inputs_sha256=sha(root / 'INPUTS.json'),
                runtime_sha256=sha(root / 'features/runtime.json'),
                counts=dict(warmup_calls=3, measured_calls=5, completed_action_nfe=80))
            scores, differences = collect_scores(root, cat, complete)
            np.testing.assert_array_equal(scores, np.ones((1, 4)))
            self.assertEqual(differences, 0)
            # Labels and episode pairing must fail closed, rather than be silently repaired.
            cat['transitions'][0]['k4_rmse'] = .126
            with self.assertRaises(AssertionError):
                collect_scores(root, cat, complete)


if __name__ == '__main__':
    unittest.main(verbosity=2)
