"""CPU checks for cohort coverage, phase IDs, and rejecting mismatched first actions."""
import unittest
from common import ROOT, read, selected_cases, cases, budget_for, verify_first_action, canonical_pair, load_source


class FirstPlanProtocolTests(unittest.TestCase):
    def test_exact_cohort_and_phase_partition(self):
        d = read(ROOT / 'CASES.json')
        specs = [s for cc in d['tasks'].values() for s in cc]
        self.assertEqual(len(specs), 112)
        self.assertEqual(len(d['reused']), 8)
        keys = {(s['task'], s['pair_sha256']) for s in specs + d['reused']}
        self.assertEqual(len(keys), 120)
        self.assertEqual(keys, {(s['task'], s['pair_sha256']) for s in d['all_scenes']})
        self.assertEqual(sum(s['phase'] == 'remaining_failures' for s in specs), 10)
        self.assertEqual(sum(s['phase'] == 'success_guards' for s in specs), 102)
        for task, cc in d['tasks'].items():
            self.assertEqual([s['case_id'] for s in cc], list(range(len(cc))))
            for phase in ('remaining_failures', 'success_guards'):
                for s in selected_cases(task, phase):
                    self.assertEqual(cases(task)[s['case_id']], s)
                    self.assertEqual(budget_for(s, 0), 165)
                    self.assertEqual(budget_for(s, 1), 97)
                    self.assertEqual(budget_for(s, 200), 97)

    def test_first_action_mismatch_stops_before_execution(self):
        g = dict(plans=[dict(action_sha256='paired action')])
        self.assertTrue(verify_first_action(0, 'paired action', g))
        with self.assertRaisesRegex(AssertionError, 'First165 action'):
            verify_first_action(0, 'different action', g)
        self.assertIsNone(verify_first_action(1, 'different action', g))

    def test_legacy_canonical_and_numeric_budget(self):
        s = next(s for s in cases('open_laptop') if s['phase'] == 'remaining_failures')
        p = canonical_pair(s['task'], s['case_id'])
        self.assertNotIn('task', p)
        low = load_source(s)
        self.assertEqual(low['plans'][0]['budget'], 'terminal_plain_b97')
        self.assertEqual(low['plans'][0]['layer_calls'], 97)
        self.assertNotIn('input_sha256', low['plans'][0])
        self.assertEqual(load_source(s, 'source_global50')['plans'][0]['layer_calls'], 165)


if __name__ == '__main__':
    unittest.main()
