"""CPU-only causal/history/data-split checks; no GPU or experimental data is touched."""
import copy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import common
import learning as L
from temporal_probe import History,temporal_readout

def rows():
    rng=np.random.default_rng(72);result=[]
    for task in ('a','b','c','d'):
        for episode in range(3):
            for plan in range(9):
                x=rng.normal(size=41);signal=float(rng.uniform(0,2));gain=.002*signal-.001
                result.append(dict(task=task,episode=f'{task}:{episode}',history_valid=plan>0,
                    errors=[.003+gain,.003],features=dict(input=x[:14].tolist(),prefix=x[14:33].tolist(),motion=x[33:].tolist(),
                        temporal_raw=[signal,1.],world_raw=[float(rng.uniform()),1.],residual_raw=[float(rng.uniform()),1.])))
    return result

class HistoryTest(unittest.TestCase):
    def test_owned_buffers_and_resets(self):
        h=History();k=torch.ones(1,3,4);v=k.clone();r=torch.ones(1,2,4);m=torch.ones(1,2,5,dtype=torch.bool)
        self.assertEqual(h.reason('a',k,v,m),'first_plan');h.commit('a',k,v,r,m,0)
        ptr=h.k.data_ptr();k.zero_();r.zero_();m.zero_()
        self.assertEqual(h.k.sum(),12);self.assertEqual(h.residual.sum(),8)
        self.assertEqual(h.reason('a',k,v,m),'visibility_changed')
        self.assertEqual(h.reason('b',k,v,m),'instruction_or_episode_changed')
        self.assertEqual(h.reason('a',k[:,:2],v,m),'shape_or_dtype_changed')
        h.commit('a',k,v,r,m,1);self.assertEqual(ptr,h.k.data_ptr());self.assertEqual(h.plan_index,1)
        h.reset();self.assertIsNone(h.plan_index);self.assertIsNone(h.v)

    def test_matched_query_intervention(self):
        def attention(q,k,v,num_heads,ctx_mask):
            logits=q@k.transpose(-1,-2)/(q.shape[-1]**.5)
            return logits.masked_fill(~ctx_mask,float('-inf')).softmax(-1)@v
        module=types.ModuleType('fastwam.models.wan22.mot');module.flash_attention=attention
        torch.manual_seed(2)
        q=torch.randn(1,2,4);ka=torch.randn(1,3,4);va=torch.randn(1,3,4)
        k=torch.randn(1,5,4);v=torch.randn(1,5,4);m=torch.ones(1,2,8,dtype=torch.bool)
        gate=torch.ones(1,1,4);r=torch.ones(1,2,4);w=torch.eye(4)
        with patch.dict(sys.modules,{'fastwam.models.wan22.mot':module}):
            same=temporal_readout(q,ka,va,k,v,k.clone(),v.clone(),m,gate,r,r,w,1)
            self.assertTrue(torch.equal(same[[0,2,4]],torch.zeros(3)))
            before=q.clone();old=v+1
            a=temporal_readout(q,ka,va,k,v,k,old,m,gate,r,r,w,1)
            b=temporal_readout(-q,ka,va,k,v,k,old,m,gate,r,r,w,1)
            self.assertGreater(a[0],0);self.assertNotEqual(float(a[0]),float(b[0]))
            self.assertTrue(torch.equal(q,before));self.assertEqual(float(a[2]),1.)

class LearningTest(unittest.TestCase):
    def test_weights_are_episode_and_task_balanced(self):
        r=rows();r.extend(copy.deepcopy(r[:9]));w=L.weights(r)
        for task in ('a','b','c','d'):
            self.assertAlmostEqual(sum(x for x,row in zip(w,r) if row['task']==task),.25)
        for episode in sorted({x['episode'] for x in r}):
            self.assertAlmostEqual(sum(x for x,row in zip(w,r) if row['episode']==episode),1/12)

    def test_nested_task_isolation_and_signal(self):
        r=rows();p,c,folds=L.nested_oof(r,'temporal')
        for f in folds:self.assertTrue(all(not e.startswith(f['held_out_task']+':') for e in f['training_episodes']))
        self.assertGreater(L.macro(L.episode_stats(r,L.rank_choices(p,r)),'advantage'),0)
        self.assertEqual(len(p),len(r));self.assertTrue(np.isfinite(p).all())
        self.assertTrue(all(c[i]==1 for i,row in enumerate(r) if not row['history_valid']))

    def test_budget_fallback_ties_and_signed_gain(self):
        r=rows()[:9]
        cal=L.calibrate(np.arange(9)/10,r)
        choices=L.choose(np.arange(9)/10,r,cal)
        self.assertEqual(choices[0],1);self.assertLessEqual(97+68*choices.mean(),138)
        ties=L.calibrate(np.ones(9),r)
        self.assertEqual(L.choose(np.ones(9),r,ties).sum(),1)
        negative=L.calibrate(-np.ones(9),r)
        self.assertEqual(negative['threshold'],0);self.assertEqual(L.choose(-np.ones(9),r,negative).sum(),1)
        invalid=[dict(history_valid=False) for _ in range(2)]
        self.assertTrue(L.calibrate([0,0],invalid)['unavoidable_overflow'])

    def test_rank_matched_histograms(self):
        r=rows();a=L.rank_choices(np.arange(len(r)),r);b=L.rank_choices(-np.arange(len(r)),r)
        for e in {x['episode'] for x in r}:
            ids=[i for i,x in enumerate(r) if x['episode']==e]
            self.assertEqual(a[ids].sum(),b[ids].sum())

    def test_gate_stop_extra_and_pass(self):
        self.assertEqual(L.gate_decision(1,1,[[.1,.1],[2,2]],.5,False),'pass')
        self.assertEqual(L.gate_decision(1,1,[[-.1,.1],[2,2]],.5,False),'extra_confirmation')
        self.assertEqual(L.gate_decision(1,1,[[-.1,.1],[2,2]],.5,True),'stop_unconfirmed')
        self.assertEqual(L.gate_decision(1,1,[[.1,.1],[2,2]],.99,False),'stop')
        self.assertEqual(L.gate_decision(1,-1,[[.1,.1],[2,2]],.1,False),'stop')

    def test_fit_and_confirmation_are_separate_and_frozen(self):
        data=rows();access=[]
        def load(ids):
            access.append(ids)
            self.assertIn(ids,([0,1,2],[3]))
            return data,{}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'MANIFEST.json').write_text('{}')
            with patch.object(L,'ROOT',root),patch.object(L,'load_data',load):L.fit_deployment()
            self.assertEqual(access,[[0,1,2],[3]])
            fit=common.read(root/'deployment/FIT.json');digest=common.sha(root/'deployment/FIT.json')
            self.assertFalse(fit['confirmation_read'])
            def confirm_load(ids):self.assertEqual(ids,[4,5]);return data,{}
            with patch.object(L,'ROOT',root),patch.object(L,'load_data',confirm_load),patch.object(common,'bundle',lambda:fit):
                L.confirm()
            self.assertEqual(digest,common.sha(root/'deployment/FIT.json'))

    def test_split_maps_and_schedules(self):
        p=common.protocol();sets=list(p['split_scene_ids'].values())
        flat=[i for group in sets for i in group];self.assertEqual(sorted(flat),list(range(13)))
        for b,arm in common.masks().items():
            self.assertEqual(b,sum(not x for row in arm['mask'] for x in row))
            self.assertFalse(any(arm['mask'][0]));self.assertFalse(any(arm['mask'][1][:3]))
        with patch.dict('os.environ',TEMPORAL_PHASE='confirm'):self.assertEqual(common.scene_id(0),4)

class RouterTest(unittest.TestCase):
    def test_teacher_features_precede_labels_and_online_one_suffix(self):
        # Replace only GPU/backend construction; exercise the real dispatch.
        fake=types.ModuleType('validation_runtime');fake.ValidationSegments=object
        legacy=types.ModuleType('legacy_runtime');legacy.GraphLoop=object
        with patch.dict(sys.modules,{'validation_runtime':fake,'legacy_runtime':legacy}):
            import temporal_router as T
        r=T.Router.__new__(T.Router);r.method='teacher';r.warming=False;r.episode=('t',0,1);r.prompt='p';r.plan_index=1
        r.force_budget=None;r.disable_selector=False;r.fit=None;r.proprio=np.zeros(14);r.history=History()
        k=torch.ones(1,3,4);v=k.clone();mask=torch.ones(1,2,5,dtype=torch.bool);res=torch.ones(1,2,4)
        r.history.commit((*r.episode,'p'),k,v,res,mask,0)
        r.prefix=lambda *args:tuple(range(9));r.probe=types.SimpleNamespace(current=lambda state,args:(None,None,None,k,v,mask,None,res))
        r.features=lambda *args:rows()[0]['features'];events=[]
        r.suffix={b:(lambda state,*args,b=b:events.append(b) or torch.ones(1,32,14)*b/300) for b in (97,165,300)}
        r.bank={b:dict(mask_sha256=str(b)) for b in (97,165,300)}
        r.on_features=lambda *args:events.append('features');r.on_labels=lambda *args:events.append('labels')
        r(torch.zeros(1,32,14))
        self.assertEqual(events,['features',97,165,300,'labels']);self.assertEqual(r.last['total_collection_layer_calls'],496)
        r.method='temporal';r.fit={'models':{'temporal':{'model':{},'calibration':{'threshold':.5}}}}
        events.clear()
        with patch.object(T,'predict',lambda *args:np.array([1.])):r(torch.zeros(1,32,14))
        self.assertEqual(events,[165])
        r.history.reset();events.clear()
        with patch.object(T,'predict',side_effect=AssertionError('Fallback should not predict')):r(torch.zeros(1,32,14))
        self.assertEqual(events,[165]);self.assertEqual(r.last['fallback_reason'],'first_plan')
        r.method='fixed97';r.history.reset();events.clear();r(torch.zeros(1,32,14))
        self.assertEqual(events,[97]);self.assertIsNone(r.history.k)

class ResumeTest(unittest.TestCase):
    def test_only_complete_validated_episode_is_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(common,'ROOT',root),patch.object(common,'metadata',lambda method:dict(method=method)),patch.object(common,'masks',lambda:{165:dict(mask_sha256='mask')}):
                common.write(root/'MANIFEST.json',{})
                pair=common.pair_path('a',0);common.write(pair,{})
                common.write(root/'SCENES_COMPLETE.json',dict(files={str(pair):common.sha(pair)}))
                data=common.data_folder('a',0);data.mkdir(parents=True);(data/'partial.tmp').write_text('interrupted')
                self.assertIsNone(common.read_episode('a','teacher',0))
                video=root/'video.mp4';video.write_bytes(b'fixture-video')
                gate=root/'gate.json';common.write(gate,dict(passed=True))
                common.write(data/'COMPLETE.json',dict(plans=1,manifest_sha256=common.sha(root/'MANIFEST.json'),files={}))
                record=dict(task='a',method='teacher',episode_id=0,manifest_sha256=common.sha(root/'MANIFEST.json'),
                    replans=1,success=True,pair_sha256=common.sha(pair),video_path=str(video),video_sha256=common.sha(video),runtime_files={},
                    plans=[dict(budget=165,layer_calls=165,prefix_calls=33,suffix_calls=132,mask_sha256='mask',
                        warmup_gate_path=str(gate),warmup_gate_sha256=common.sha(gate))])
                common.write(common.episode_path('a','teacher',0),record)
                self.assertEqual(common.read_episode('a','teacher',0),record)
                video.write_bytes(b'changed')
                with self.assertRaises(AssertionError):common.read_episode('a','teacher',0)

if __name__=='__main__':unittest.main()
