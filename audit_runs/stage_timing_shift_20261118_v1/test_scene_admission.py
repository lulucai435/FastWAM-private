import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scene_admission import next_candidate, record_event


SPEC = dict(tasks=['task'], scenes_per_task=6, task_seed_starts={'task': 1000},
            seed_stride=100, max_seed_candidates=3)


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patcher = patch('common.protocol', return_value=SPEC)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.temp.cleanup()

    def candidate(self, scene):
        return next_candidate(self.root, 'task', scene, 1000, 3)

    def test_independent_seed_intervals_include_scene_five(self):
        self.assertEqual(self.candidate(0), 1000)
        self.assertEqual(self.candidate(5), 1500)
        record_event(self.root, 'task', 0, 1000, 'expert_rejected')
        self.assertEqual(self.candidate(0), 1001)
        self.assertEqual(self.candidate(1), 1100)

    def test_started_or_expert_accepted_candidate_retried_after_interruption(self):
        record_event(self.root, 'task', 1, 1100, 'candidate_started')
        record_event(self.root, 'task', 1, 1100, 'expert_accepted')
        self.assertEqual(self.candidate(1), 1100)
        record_event(self.root, 'task', 1, 1100, 'reconstruction_rejected')
        self.assertEqual(self.candidate(1), 1101)

    def test_policy_result_files_cannot_change_admission(self):
        (self.root / 'RESULTS.json').write_text(json.dumps({'success': False, 'trigger_plan': 3}))
        self.assertEqual(self.candidate(0), 1000)
        (self.root / 'RESULTS.json').write_text(json.dumps({'success': True, 'trigger_plan': 1}))
        self.assertEqual(self.candidate(0), 1000)

    def test_exhaustion_stops_without_spilling_into_another_band(self):
        for seed in range(1000, 1003):
            record_event(self.root, 'task', 0, seed, 'expert_rejected')
        with self.assertRaises(AssertionError):
            self.candidate(0)
        self.assertEqual(self.candidate(1), 1100)


if __name__ == '__main__':
    unittest.main()
