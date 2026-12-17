import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import trial
from scheduling import solve
from diagnostics import similarity_metrics

class ProfileTests(unittest.TestCase):
    def test_cosine_axes_and_zero_convention(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(10,30,1,2,4)).astype(np.float32)
        x[0,0]=0;x[1,0]=0
        m=similarity_metrics(torch.from_numpy(x))['cosine']
        self.assertEqual(m.shape,(30,10,10))
        self.assertEqual(m[0,0,1],1);self.assertEqual(m[0,0,2],0)
        a,b=x[2,5].ravel(),x[7,5].ravel()
        self.assertAlmostEqual(float(m[5,2,7]),float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))),places=6)

    def test_original_shared_masks_reproduce_exactly(self):
        bank=trial.read(trial.ROOT/'SCHEDULES.json')['global_plans']
        for b in trial.BUDGETS:
            np.testing.assert_array_equal(solve(np.load(trial.GLOBAL/'similarity.npy'),b)[0],bank[str(b)]['mask'])

    def test_input_masks_keep_exact_per_layer_budget(self):
        rng=np.random.default_rng(10)
        x=torch.from_numpy(rng.normal(size=(10,30,1,2,4)).astype(np.float32))
        sim=similarity_metrics(x)['cosine'];bank=trial.read(trial.ROOT/'SCHEDULES.json')['global_plans']
        for b in trial.BUDGETS:
            m,_=solve(sim,b);g=np.array(bank[str(b)]['mask'])
            np.testing.assert_array_equal((~m).sum(0),(~g).sum(0))
            self.assertFalse(m[0].any());self.assertFalse(m[1,:3].any());self.assertFalse(m.all(1).any())
            self.assertEqual(int((~m).sum()),{50:165,60:138,75:97}[b])

    def test_metric_time_axis(self):
        ref=np.zeros((32,14),np.float32);a=ref.copy();a[8:]=100
        self.assertEqual(float(trial.rmse8(a,ref)),0)
        a[:8]=2;self.assertEqual(float(trial.rmse8(a,ref)),2)

    def test_resume_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=trial.Path(tmp);trial.dump(root/'MANIFEST.json',{'test':1});out=root/'state';out.mkdir();(out/'data').write_text('ok')
            with patch.object(trial,'ROOT',root):
                self.assertFalse(trial.checked(out));trial.seal(out,['data']);self.assertTrue(trial.checked(out))
                (out/'data').write_text('bad')
                with self.assertRaises(AssertionError):trial.checked(out)

if __name__=='__main__':unittest.main()
