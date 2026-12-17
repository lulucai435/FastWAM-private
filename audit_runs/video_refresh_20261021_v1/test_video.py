import unittest
import numpy as np
import torch
from video_policy import VideoPolicy,PromptCache


class PolicyTests(unittest.TestCase):
    def factory(self,period,gain=0.):
        calls=[]
        def fresh(value):
            calls.append(value)
            return ([torch.tensor([float(value)],dtype=torch.bfloat16)],
                    [torch.tensor([2.*value],dtype=torch.bfloat16)])
        return VideoPolicy(fresh,period,gain),calls

    def test_refresh_schedule_counts(self):
        for p in (1,2,3,4):
            policy,calls=self.factory(p)
            for i in range(19):
                result=policy(value=i)
                self.assertEqual(policy.last_info['index'],i)
                self.assertEqual(policy.last_info['refresh'],i<2 or i%p==0)
                self.assertEqual(float(result[0][0]),float(calls[-1]))
            self.assertEqual(calls,[i for i in range(19) if i<2 or i%p==0])
            self.assertEqual(policy.fresh_calls+policy.reuse_calls,19)

    def test_linear_uses_true_refreshes_only(self):
        policy,calls=self.factory(4,1.)
        results=[float(policy(value=i)[0][0]) for i in range(8)]
        self.assertEqual(calls,[0,1,4])
        # Extrapolation alpha is capped at 1, and true refresh indices form denominator.
        self.assertEqual(results,[0.,1.,2.,2.,4.,5.,6.,7.])
        self.assertEqual([i for i,_ in policy.history],[1,4])
        self.assertEqual(float(policy.history[0][1][0][0]),1.)
        self.assertEqual(float(policy.history[1][1][0][0]),4.)

    def test_damped(self):
        policy,_=self.factory(4,.5)
        results=[float(policy(value=i)[0][0]) for i in range(4)]
        self.assertEqual(results,[0.,1.,1.5,1.5])

    def test_future_inputs_never_used_on_skips(self):
        one,_=self.factory(4,1.);two,_=self.factory(4,1.)
        for i in range(4):
            a=one(value=i)
            b=two(value=i if i<2 else -10000)
            self.assertTrue(torch.equal(a[0][0],b[0][0]))

    def test_episode_reset(self):
        policy,calls=self.factory(3,1.)
        for i in range(5):policy(value=i)
        policy.reset()
        self.assertEqual(policy.history,[])
        self.assertEqual(float(policy(value=100)[0][0]),100.)
        self.assertEqual(policy.index,1);self.assertEqual(policy.fresh_calls,1)

    def test_text_cache_keys(self):
        calls=[]
        def encode(p):calls.append(p);return torch.tensor([len(p)]),torch.tensor([True])
        cache=PromptCache(encode)
        a=cache('one');b=cache('one');cache('two')
        self.assertIs(a,b);self.assertEqual(calls,['one','two'])

    def test_invalid_options(self):
        with self.assertRaises(AssertionError):VideoPolicy(None,0)
        with self.assertRaises(AssertionError):VideoPolicy(None,2,10.)


if __name__=='__main__':unittest.main(verbosity=2)
