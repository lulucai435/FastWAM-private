"""CPU checks for admission reproducibility and selection boundaries."""
import json
import tempfile
import unittest
from pathlib import Path

from scene_admission import next_candidate, record_event, expected_expert_rejection


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_rejected_candidates_resume_but_incomplete_candidate_retries(self):
        record_event(self.root, 'handover_block', 0, 100, 'candidate_started')
        self.assertEqual(next_candidate(self.root, 'handover_block', 0, 100, 10), 100)
        record_event(self.root, 'handover_block', 0, 100, 'expert_rejected', 'not admissible')
        record_event(self.root, 'handover_block', 0, 101, 'expert_accepted')
        # Acceptance with no saved pair may have been interrupted in reconstruction.
        self.assertEqual(next_candidate(self.root, 'handover_block', 0, 100, 10), 101)
        record_event(self.root, 'handover_block', 0, 101, 'reconstruction_rejected')
        self.assertEqual(next_candidate(self.root, 'handover_block', 0, 100, 10), 102)

    def test_next_scene_uses_canonical_seed_not_any_policy_outcome(self):
        pair = self.root / 'pairs/hanging_mug/0000.json'
        pair.parent.mkdir(parents=True)
        pair.write_text(json.dumps({'scene_seed': 105}))
        # Result files are deliberately malformed: selection must never read them.
        results = self.root / 'runs/hanging_mug/search/episodes'
        results.mkdir(parents=True)
        (results / '0000.json').write_text('policy outcome must not be consulted')
        self.assertEqual(next_candidate(self.root, 'hanging_mug', 1, 100, 10), 106)
        record_event(self.root, 'hanging_mug', 1, 106, 'expert_rejected')
        self.assertEqual(next_candidate(self.root, 'hanging_mug', 1, 100, 10), 107)

    def test_fixed_global_seed_span_and_missing_previous_scene_fail(self):
        with self.assertRaises(AssertionError):
            next_candidate(self.root, 'handover_block', 1, 100, 2)
        for seed in (100, 101):
            record_event(self.root, 'handover_block', 0, seed, 'expert_rejected')
        with self.assertRaises(AssertionError):
            next_candidate(self.root, 'handover_block', 0, 100, 2)

    def test_unexpected_errors_are_not_admission_rejections(self):
        self.assertFalse(expected_expert_rejection(RuntimeError('CUDA error')))
        self.assertFalse(expected_expert_rejection(AssertionError('other failure')))
        self.assertFalse(expected_expert_rejection(AssertionError('target_pose cannot be None for move action.')))
        namespace = {}
        exec(compile("def __init__():\n    raise AssertionError('target_pose cannot be None for move action.')\n",
                     '/sandbox/envs/utils/action.py', 'exec'), namespace)
        try:
            namespace['__init__']()
        except AssertionError as error:
            self.assertTrue(expected_expert_rejection(error))


if __name__ == '__main__':
    unittest.main()
