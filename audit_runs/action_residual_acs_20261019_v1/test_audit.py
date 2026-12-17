"""CPU proofs for scheduler optimality, budget preservation, isolation and split gates."""
import itertools
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
import protocol as p
from runtime import ActionLoop, TraceCollector
from diagnostics import similarity_metrics, gate_split
from test_legacy_runtime import FakeModel


class SchedulerTests(unittest.TestCase):
    def test_dynamic_program_against_exhaustive_search(self):
        rng=np.random.default_rng(44)
        for n in range(2,8):
            sim=rng.integers(-3,8,size=(n,n)).astype(float)
            for count in range(1,n+1):
                candidates=[(p.schedule_score(sim,(0,)+c),(0,)+c)
                            for c in itertools.combinations(range(1,n),count-1)]
                expected=min(candidates,key=lambda x:(-x[0],x[1]))
                actual,score=p.optimal_updates(sim,count)
                self.assertEqual((score,tuple(actual)),expected)

    def test_tie_breaking_and_exact_budgets(self):
        updates,score=p.optimal_updates(np.ones((10,10)),4)
        self.assertEqual(updates,[0,1,2,3])
        for fraction,count in [(25,68),(50,135),(75,203)]:
            a,meta=p.solve_mask(np.ones((30,10,10)),fraction)
            self.assertEqual(int(a.sum()),count)
            np.testing.assert_array_equal(a.sum(0),p.fixed_mask(fraction).sum(0))
            self.assertFalse(a[0].any())
            self.assertFalse(a.all(1).any())
            again,other=p.solve_mask(np.ones((30,10,10)),fraction)
            np.testing.assert_array_equal(a,again)
            self.assertEqual(meta,other)
            self.assertTrue(meta['repairs'])

    def test_repair_minimum_loss_and_does_not_empty_donor(self):
        # Generalized small repair case permits independent enumeration of best swap.
        mask=np.array([[0,0,0],[0,0,1],[1,1,1],[1,0,0]],dtype=bool)
        sims=np.random.default_rng(9).random((3,4,4))
        options=[]
        for l in range(3):
            old=np.flatnonzero(~mask[:,l]).tolist()
            for donor in old:
                if donor and (~mask[donor]).sum()>1:
                    new=sorted(set(old)-{donor}|{2})
                    options.append((p.schedule_score(sims[l],old)-p.schedule_score(sims[l],new),l,donor))
        repaired,changes=p.repair_empty_steps(mask,sims)
        best=min(options)
        self.assertEqual((changes[0]['score_loss'],changes[0]['layer'],changes[0]['from_step']),best)
        np.testing.assert_array_equal(mask.sum(0),repaired.sum(0))
        self.assertFalse(repaired.all(1).any())

    def test_reject_invalid_masks(self):
        a=p.fixed_mask(50).copy();a[0,0]=True
        with self.assertRaises(AssertionError):p.validate_mask(a,50)
        a=p.fixed_mask(50).copy();a[1]=True
        with self.assertRaises(AssertionError):p.validate_mask(a,50)
        a=p.fixed_mask(50).copy();a[1,0]=not a[1,0]
        with self.assertRaises(AssertionError):p.validate_mask(a,50)


class FeatureTests(unittest.TestCase):
    def test_cosine_magnitude_and_zero_cases(self):
        x=torch.ones(10,30,1,2,2,dtype=torch.bfloat16)
        x[0]=0;x[1]=0;x[3]=2;x[4]=-1
        a=similarity_metrics(x)
        self.assertEqual(a['cosine'][0,0,1],1)
        self.assertEqual(a['cosine'][0,0,2],0)
        self.assertAlmostEqual(float(a['cosine'][0,2,3]),1)
        self.assertAlmostEqual(float(a['cosine'][0,2,4]),-1)
        self.assertAlmostEqual(float(a['relative_rmse'][0,2,3]),.5)
        self.assertAlmostEqual(float(a['norm_ratio'][0,2,3]),.5)
        self.assertTrue(a['low_norm'][0,0])
        self.assertTrue(all(np.isfinite(v).all() for v in a.values()))

    def test_actual_cache_path_resets_across_inputs(self):
        module=types.ModuleType('fastwam.models.wan22.mot')
        module.flash_attention=lambda q,**kw:q
        with patch.dict('sys.modules',{'fastwam.models.wan22.mot':module}):
            model=FakeModel();mask=p.fixed_mask(50);loop=ActionLoop(model,mask=mask)
            def run(initial):
                return loop(initial,initial,initial,[initial]*30,[initial]*30,initial,
                            torch.arange(10.),torch.full((10,),-.1))
            first=None
            for initial in [torch.ones(1,1,2),torch.full((1,1,2),7.),torch.ones(1,1,2)]:
                model.mot.executed.clear();actual=run(initial)
                state=initial.clone();cached=[None]*30
                for row in mask:
                    hidden=state
                    for l,skip in enumerate(row):
                        if skip:hidden=hidden+cached[l]
                        else:
                            before=hidden
                            hidden=hidden+hidden*.001+(l+1)*.0001
                            cached[l]=hidden-before
                    state=state+hidden*-.1
                torch.testing.assert_close(actual,state,rtol=0,atol=0)
                self.assertEqual(len(model.mot.executed),165)
                if first is None:first=actual.clone()
            torch.testing.assert_close(actual,first,rtol=0,atol=0)

    def test_trace_copies_preserve_values_and_bf16(self):
        c=TraceCollector();x=torch.ones(1,2,3,dtype=torch.bfloat16)
        for t in range(10):
            for l in range(30):c(t,l,x,x+1,x,False)
        x.fill_(9)
        data=c.finish()
        self.assertEqual(data['input'].dtype,torch.bfloat16)
        self.assertTrue((data['input']==1).all())
        self.assertTrue((data['output']==2).all())
        with self.assertRaises(AssertionError):c(0,0,x,x,x,False)


class ProvenanceTests(unittest.TestCase):
    def test_split_manifest_episode_isolation(self):
        g=p.validate_splits()
        self.assertEqual([len(v) for v in g.values()],[36,36,36])

    def test_calibration_only_schedule_fit_and_tamper_rejection(self):
        real=p.ROOT
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ['INPUTS.json','skip_schedule.json']:
                (root/name).write_bytes((real/name).read_bytes())
            p.dump(root/'experiment_manifest.json',{'files':{}})
            p.dump(root/'source_manifest.json',{'files':{}})
            with patch.object(p,'ROOT',root):
                for s in p.states('calibration'):
                    d=root/'features'/'calibration'/f"state_{s['id']:03d}"
                    d.mkdir(parents=True)
                    np.savez(d/'similarities.npz',cosine=np.ones((30,10,10),dtype=np.float32))
                    p.seal(d,['similarities.npz'],state_id=s['id'],split='calibration')
                # Poison held-out files: any attempt to fit them must fail.
                for split in ['validation','test']:
                    for s in p.states(split):
                        d=root/'features'/split/f"state_{s['id']:03d}"
                        d.mkdir(parents=True);(d/'similarities.npz').write_bytes(b'not an npz')
                p.build_schedules(root)
                receipt=p.verified(root/'schedules');self.assertTrue(receipt)
                self.assertEqual(len(receipt['files']),12)
                for family in ['fixed','global','task','single']:
                    for f in p.FRACTIONS:
                        path=root/'schedules'/f'{family}_{f}.json'
                        mask,digest=p.load_schedule(path,0 if family in ['task','single'] else None)
                        self.assertEqual(sum(map(sum,mask)),{25:68,50:135,75:203}[f])
                path=root/'schedules'/'global_25.json'
                obj=p.read(path);obj['plans']['global']['mask_step_by_layer'][1][0]=not obj['plans']['global']['mask_step_by_layer'][1][0]
                p.dump(path,obj)
                with self.assertRaises(AssertionError):p.load_schedule(path)

    def test_receipt_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);(d/'x').write_text('before')
            with patch.object(p,'identity',return_value={'test':True}):
                p.seal(d,['x']);self.assertTrue(p.verified(d))
                (d/'x').write_text('after')
                with self.assertRaises(AssertionError):p.verified(d)

    def test_test_partition_requires_frozen_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            with patch('diagnostics.verified',return_value=False):
                with self.assertRaises(AssertionError):gate_split(d,'validation')
            with patch('diagnostics.verified',return_value=True):
                p.dump(d/'selection'/'candidate.json',{'candidate':None})
                with self.assertRaises(AssertionError):gate_split(d,'test')
                p.dump(d/'selection'/'candidate.json',{'candidate':{'fraction':25}})
                gate_split(d,'test')


class GateTests(unittest.TestCase):
    def test_independent_error_tail_and_latency_constraints(self):
        fixed={'mean_rmse':1.,'p90_rmse':2.}
        self.assertTrue(p.gate({'mean_rmse':.6,'p90_rmse':1.9},fixed,80,100)['passed'])
        self.assertFalse(p.gate({'mean_rmse':.6,'p90_rmse':2.1},fixed,80,100)['passed'])
        self.assertFalse(p.gate({'mean_rmse':.8,'p90_rmse':1.9},fixed,80,100)['passed'])
        self.assertFalse(p.gate({'mean_rmse':.6,'p90_rmse':1.9},fixed,95,100)['passed'])


if __name__=='__main__':unittest.main()
