import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import trial

class TrialTests(unittest.TestCase):
    def test_error_uses_first_eight_time_steps_and_all_dimensions(self):
        ref=np.zeros((32,14),dtype=np.float32);a=ref.copy();a[8:]=100
        self.assertEqual(float(trial.rmse8(a,ref)),0.)
        a[:8]=2
        self.assertEqual(float(trial.rmse8(a,ref)),2.)
        a[:8]=0;a[:8,13]=1
        self.assertAlmostEqual(float(trial.rmse8(a,ref)),float(np.sqrt(1/14)),places=6)

    def test_equal_per_layer_cost_and_protected_prefix(self):
        bank=trial.read(trial.ROOT/'SCHEDULES.json')
        for t,entry in bank['tasks'].items():
            self.assertEqual(len(entry['calibration_state_ids']),3)
            for b in trial.BUDGETS:
                m=np.asarray(entry['budgets'][str(b)]['mask']);g=np.asarray(bank['global_plans'][str(b)]['mask'])
                np.testing.assert_array_equal((~m).sum(0),(~g).sum(0))
                self.assertFalse(m[0].any());self.assertFalse(m[1,:3].any());self.assertFalse(m.all(1).any())
                self.assertEqual(int((~m).sum()),{50:165,60:138,75:97}[b])

    def test_calibration_evaluation_episode_disjoint(self):
        bank=trial.read(trial.ROOT/'SCHEDULES.json');rows=trial.read(trial.ROOT/'INPUTS.json')
        cal={v['calibration_episode'] for v in bank['tasks'].values()}
        self.assertFalse(cal & {s['episode_index'] for s in rows})
        self.assertEqual(len(rows),142)

    def test_resume_rejects_modified_or_foreign_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=trial.Path(tmp);trial.dump(root/'MANIFEST.json',{'test':1});out=root/'collected';out.mkdir();(out/'data.txt').write_text('ok')
            with patch.object(trial,'ROOT',root):
                self.assertFalse(trial.checked(out));trial.seal(out,['data.txt']);self.assertTrue(trial.checked(out))
                (out/'data.txt').write_text('bad')
                with self.assertRaises(AssertionError):trial.checked(out)
                (out/'data.txt').write_text('ok');trial.dump(root/'MANIFEST.json',{'test':2})
                with self.assertRaises(AssertionError):trial.checked(out)

if __name__=='__main__':unittest.main()
