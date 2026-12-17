"""CPU fixtures test provenance failures, recomputation, and gate exclusion."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

import analyze
from experiment_io import read, sha, write


class AnalysisTests(unittest.TestCase):
    def make_committed_fixture(self, root):
        arms = [arm for arm in analyze.collect.load_arms(analyze.ROOT / 'SCHEDULES.json')
                if arm['name'] in ('full', 'global50', 'global60')]
        row = dict(id=0, split='screen', evaluation_role='screen', task_index=0,
                   episode_index=37, frame_index=48, file=str(root / 'input.npz'))
        np.savez(root / 'input.npz', observation=np.zeros(2))
        row['observation_sha256'] = sha(row['file'])
        identity = dict(manifest_sha256='fixture-manifest', cohort_sha256='fixture-cohort',
                        schedules_sha256='fixture-schedules', baseline_schedules_sha256='fixture-baseline',
                        collector_sha256='fixture-collector', runtime_controls_sha256='fixture-controls',
                        prior_collector_sha256='fixture-prior')
        runtime = root / 'runtime'
        runtime.mkdir()
        write(runtime / 'RUNTIME.json', dict(**identity, diagnostic_only=True,
            deployment_latency_measured=False, sr_measured=False))
        (runtime / 'CONFIG.yaml').write_text('fixture: true\n')
        folder = root / 'state'
        folder.mkdir()
        reference = np.zeros((32, 14), dtype=np.float32)
        actions = np.stack([reference + value for value in (0., .1, .2)])
        step_calls = np.asarray([(~np.asarray(arm['mask'])).sum(1) for arm in arms])
        arrays = dict(arm_names=np.asarray([arm['name'] for arm in arms]),
            cache_dtypes=np.asarray([arm['cache_dtype'] for arm in arms]), actions=actions,
            reference=reference, calls=np.asarray([arm['calls'] for arm in arms]),
            per_step_calls=step_calls, **analyze.collect.error_metrics(actions, reference),
            baseline_names=np.asarray(['full', 'global50', 'global60']), baseline_actions=actions.copy(),
            baseline_calls=np.asarray([300, 165, 138]))
        state = dict(input=row, arm_names=arrays['arm_names'].tolist(), cache_dtypes=arrays['cache_dtypes'].tolist(),
            actual_calls=arrays['calls'].tolist(), per_step_calls=step_calls.tolist(),
            gates=list(analyze.REQUIRED_GATES), archive_comparison=None, archive_receipt_sha256=None,
            runtime_path=str(runtime), runtime_files={str(runtime / name): sha(runtime / name)
                for name in ('RUNTIME.json', 'CONFIG.yaml')}, elapsed_diagnostic_seconds=1.)
        write(folder / 'STATE.json', state)
        self.commit(folder, arrays, row, identity)
        return folder, row, arms, identity, arrays, analyze.read(analyze.collect.BASELINE_FILE)

    def commit(self, folder, arrays, row, identity):
        np.savez(folder / 'arrays.npz', **arrays)
        write(folder / 'COMPLETE.json', dict(**identity, input_sha256=row['observation_sha256'],
            files={name: sha(folder / name) for name in ('STATE.json', 'arrays.npz')}))

    def test_committed_state_recomputes_metrics_and_rejects_corrupt_or_false_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            folder, row, arms, identity, original, baseline = self.make_committed_fixture(Path(directory))
            result = analyze.validate_state(folder, row, arms, identity, baseline)
            self.assertAlmostEqual(result['metrics']['global50']['rmse8'], .1, places=7)
            for mutation in ('metric', 'actual_calls', 'nonfinite'):
                arrays = {name: value.copy() for name, value in original.items()}
                if mutation == 'metric':
                    arrays['rmse8'][1] += .1
                elif mutation == 'actual_calls':
                    arrays['calls'][1] -= 1
                else:
                    arrays['actions'][1, 0, 0] = np.nan
                self.commit(folder, arrays, row, identity)
                with self.subTest(mutation=mutation), self.assertRaises(AssertionError):
                    analyze.validate_state(folder, row, arms, identity, baseline)
            self.commit(folder, original, row, identity)
            with (folder / 'arrays.npz').open('ab') as handle:
                handle.write(b'uncommitted corruption')
            with self.assertRaises(AssertionError):
                analyze.validate_state(folder, row, arms, identity, baseline)

    def test_reproduction_gates_excluded_and_paired_task_bootstrap_retains_sign(self):
        arms = [dict(name=name, family='factorial', calls=138, cache_dtype='bfloat16', mask_sha256=name)
                for name in ('qfixed_plain_b138', 'exchange1')]
        rows, states = [], []
        for task in range(2):
            for episode in range(2):
                row = dict(id=len(rows), split='screen', evaluation_role='screen', task_index=task,
                           episode_index=task * 100 + episode, frame_index=0)
                rows.append(row)
                states.append(dict(row=row, metrics={name: {metric: value for metric in analyze.METRICS}
                    for name, value in (('qfixed_plain_b138', 1.), ('exchange1', 2.))}))
        gate_row = dict(id=4, split='validation', evaluation_role='reproduction_gate', task_index=0,
                        episode_index=999, frame_index=0)
        rows.append(gate_row)
        states.append(dict(row=gate_row, metrics={name: {metric: 999. for metric in analyze.METRICS}
            for name in ('qfixed_plain_b138', 'exchange1')}, gates=['fixture gate'],
            archive_comparison={'full': {'exact': True}}, actual_calls=[138, 138]))
        result = analyze.build_results(rows, arms, states, identity={'manifest_sha256': 'fixture'}, repeats=100)
        self.assertTrue(result['complete'])
        self.assertEqual(result['verified_screen_states'], 4)
        self.assertEqual(result['verified_reproduction_gates'], 1)
        self.assertEqual(result['arms'][0]['metrics']['rmse8']['mean'], 1.)
        comparison = result['comparisons'][0]['metrics']['rmse8']
        self.assertEqual(comparison['macro_mean_difference'], -1.)
        self.assertEqual(comparison['ratio_of_macro_means'], .5)
        self.assertEqual(comparison['ci95'], [-1., -1.])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            analyze.publish(out, result, states, arms)
            complete = read(out / 'COMPLETE.json')
            self.assertTrue(complete['analysis_complete'] and complete['collection_complete'])
            for name, digest in complete['files'].items():
                self.assertEqual(sha(out / name), digest)
            with (out / 'per_state.csv').open() as handle:
                exported = list(csv.DictReader(handle))
            self.assertEqual(len(exported), 8)
            self.assertTrue(all(row['split'] == 'screen' for row in exported))
        partial = analyze.build_results(rows, arms, states[1:], repeats=100)
        self.assertFalse(partial['complete'])
        self.assertEqual(len(partial['missing_states']), 1)
        self.assertEqual(partial['verified_screen_states'], 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
