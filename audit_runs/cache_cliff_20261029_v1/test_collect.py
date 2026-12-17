"""CPU checks for collection integrity gates; no claim of GPU verification."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import collect


class CollectionIntegrity(unittest.TestCase):
    def test_counter_tracks_executed_calls_and_rejects_wrong_skip(self):
        mask = np.zeros((10, 30), dtype=bool)
        mask[2:, 1:] = True
        counter = collect.CallCounter(mask)
        for step in range(10):
            for layer in range(30):
                counter(step, layer, None, None, None, bool(mask[step, layer]))
        self.assertEqual(counter.finish(), 68)
        self.assertEqual(counter.per_step, [30, 30] + [1] * 8)
        with self.assertRaises(AssertionError):
            collect.CallCounter(mask)(0, 0, None, None, None, True)

    def test_counter_rejects_missing_or_out_of_order_execution(self):
        counter = collect.CallCounter(np.zeros((10, 30), dtype=bool))
        with self.assertRaises(AssertionError):
            counter.finish()
        with self.assertRaises(AssertionError):
            counter(0, 1, None, None, None, False)

    def test_archive_comparison_detects_single_bf16_sized_change(self):
        baseline = np.zeros((3, 32, 14), dtype=np.float32)
        changed = baseline.copy()
        changed[2, 0, 0] = 1 / 1024
        result = collect.compare_archive(changed, baseline)
        self.assertTrue(result['full']['exact'])
        self.assertTrue(result['global50']['exact'])
        self.assertFalse(result['global60']['exact'])
        self.assertEqual(result['global60']['max_abs'], 1 / 1024)

    def test_resume_rejects_changed_schedule_and_corrupt_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            identity = {'manifest_sha256': 'manifest', 'schedules_sha256': 'schedule'}
            row = {'observation_sha256': 'observation'}
            collect.save_npz(folder / 'arrays.npz', value=np.arange(3))
            collect.dump(folder / 'STATE.json', {'input': row})
            collect.dump(folder / 'COMPLETE.json', dict(**identity,
                input_sha256=row['observation_sha256'],
                files={name:collect.sha(folder / name) for name in ('arrays.npz', 'STATE.json')}))
            self.assertTrue(collect.checked(folder, identity, row))
            with self.assertRaises(AssertionError):
                collect.checked(folder, dict(identity, schedules_sha256='changed'), row)
            with (folder / 'arrays.npz').open('ab') as handle:
                handle.write(b'corrupt')
            with self.assertRaises(AssertionError):
                collect.checked(folder, identity, row)

    def test_protected_prefix_and_empty_steps_are_rejected(self):
        mask = np.zeros((10, 30), dtype=bool)
        mask[1, 1] = True
        with self.assertRaises(AssertionError):
            collect.validate_mask(mask)
        mask[1, 1] = False
        mask[5] = True
        with self.assertRaises(AssertionError):
            collect.validate_mask(mask)

    def test_sealed_real_cohort_and_archives_are_consistent(self):
        # This runs on the existing CPU artifacts, without loading the model.
        rows = collect.load_rows(collect.ROOT / 'COHORT.json')
        arms = collect.load_arms(collect.ROOT / 'SCHEDULES.json')
        self.assertEqual(len(rows), 178)
        self.assertGreater(len(arms), 10)
        specification = collect.read(collect.BASELINE_FILE)
        for split in ('validation', 'test'):
            selected = next(row for row in rows if row['split'] == split)
            actions, digest = collect.archive_actions(selected, specification)
            self.assertEqual(actions.shape, (3, 32, 14))
            self.assertEqual(len(digest), 64)


if __name__ == '__main__':
    unittest.main()
