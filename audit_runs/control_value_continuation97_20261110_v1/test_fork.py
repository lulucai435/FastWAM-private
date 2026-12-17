"""CPU contract tests for the single-plan intervention and exact replay gates."""
import os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import torch
import common as C
import temporal_router as R
import fork_checks as F

class ForkTest(unittest.TestCase):
    def test_cohort_is_development_only_and_selection_is_reproducible(self):
        all_cases=[]
        for task,cases in C.cohort()['cases'].items():
            self.assertEqual(len(cases),6)
            for c in cases:
                self.assertIn(c['scene_id'],(0,1,2));self.assertGreater(c['plan_index'],0);self.assertLess(c['plan_index'],c['teacher_replans']-1)
                self.assertEqual(c['gain'],c['errors'][0]-c['errors'][1]);all_cases.append((task,c['scene_id']))
            for scene in (0,1,2):
                selected=[c for c in cases if c['scene_id']==scene];folder=Path(selected[0]['data_folder']);values=[]
                for i in range(1,selected[0]['teacher_replans']-1):
                    label=C.read(folder/f'{i:04d}.labels.json');e=label['errors_rmse8']
                    if e is not None:values.append((e[0]-e[1],i))
                mx=max(values,key=lambda x:(x[0],-x[1]));near=min((v for v in values if v[1]!=mx[1]),key=lambda x:(abs(x[0]),x[1]))
                self.assertEqual([c['plan_index'] for c in selected],[mx[1],near[1]])
        self.assertEqual(len(set(all_cases)),6)

    def test_exactly_one_plan_changes_budget(self):
        self.assertEqual([R.budget_for('current97_then97',i,3) for i in range(7)],[165,165,165,97,97,97,97])
        self.assertEqual([R.budget_for('current165_then97',i,3) for i in range(7)],[165,165,165,165,97,97,97])

    def router(self,arm):
        r=R.Router.__new__(R.Router);r.arm=arm;r.case={'plan_index':2};r.plan_index=0;r.warming=False
        r.prefix=lambda *args:tuple(range(9));r.bank=C.masks();r.branch_output=None;r.events=[]
        r.suffix={b:(lambda state,*args,b=b:r.events.append(b) or torch.full((1,32,14),float(b))) for b in (97,165,300)}
        return r

    def test_real_router_dispatch_and_shadow_counts(self):
        for arm in ('current165_then97','current97_then97'):
            r=self.router(arm)
            for i in range(5):
                r.events.clear();a=r(torch.zeros(1,32,14));b=R.budget_for(arm,i,2)
                self.assertTrue(torch.equal(a,torch.full_like(a,float(b))))
                self.assertEqual(r.events,[97,165,300] if i==2 else [b])
                self.assertEqual(r.last['total_diagnostic_layer_calls'],496 if i==2 else b)
                self.assertEqual(r.last['shadow_extra_layer_calls'],496-b if i==2 else 0)
                self.assertEqual(r.last['is_branch'],i==2)

    def test_warmup_does_not_advance_plan_index(self):
        r=self.router('current97_then97');r.warming=True;r.warm=lambda args,state:'warm'
        self.assertEqual(r(torch.zeros(1)),'warm');self.assertEqual(r.plan_index,0);self.assertEqual(r.events,[])

    def test_duplicate_scene_has_unique_case_and_video_index(self):
        with patch.dict(os.environ,SR_TASK='click_alarmclock'):
            self.assertEqual(C.environment_scene_id(2),1);self.assertEqual(C.environment_scene_id(3),1)
            self.assertEqual(C.scene_id(2),2);self.assertEqual(C.scene_id(3),3)
            self.assertEqual(C.canonical_pair('click_alarmclock',2)['scene_seed'],C.canonical_pair('click_alarmclock',3)['scene_seed'])

    def test_input_replay_failure_stops_before_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);image=np.zeros((1,3,2,2),np.float32);proprio=np.zeros(14,np.float32)
            path=folder/'0000.inputs.npz';np.savez(path,input_image=image,proprio=proprio,prompt='p')
            C.write(folder/'0000.features.json',dict(inputs_sha256=C.sha(path)))
            c=dict(data_folder=str(folder),case_id=0,plan_index=1,teacher_replans=3)
            policy=NS(planning_calls=0,_fork_case=c,_fork_env=NS(take_action_cnt=0),_fork=dict(prebranch_plan_checks=0,progress_trace=[]))
            with patch.dict(os.environ,SR_TASK='click_alarmclock',SR_METHOD='current97_then97'),patch.object(F,'progress',return_value={}):
                F.before(policy,dict(prompt='p',input_image=image,proprio=proprio));self.assertEqual(policy._fork['prebranch_plan_checks'],1)
                with self.assertRaises(AssertionError):F.before(policy,dict(prompt='p',input_image=image+1,proprio=proprio))

    def test_prebranch_action_hash_must_match_teacher(self):
        action=torch.zeros(32,14);policy=NS(planning_calls=0,_fork_case=dict(case_id=0,plan_index=2),_fork=dict(prebranch_action_checks=0))
        with patch.dict(os.environ,SR_TASK='click_alarmclock',SR_METHOD='current97_then97'),patch.object(F,'teacher',return_value={'plans':[dict(action_sha256=F.array_sha(action))]}):
            F.after(policy,{'action':action});self.assertEqual(policy._fork['prebranch_action_checks'],1)
            with self.assertRaises(AssertionError):F.after(policy,{'action':action+1})

    def test_branch_snapshot_hash_is_order_independent_but_state_sensitive(self):
        self.assertEqual(F.digest(dict(a=1,b=[2.])),F.digest(dict(b=[2.],a=1)))
        self.assertNotEqual(F.digest(dict(a=[1.])),F.digest(dict(a=[1.00001])))

    def test_runner_protocol_contract(self):
        p=C.protocol()
        for k in ('phase_timeout_seconds','task_method_timeout_seconds','cases_per_task','seed_start'):self.assertGreater(p[k],0)
        self.assertEqual(len(p['tasks'])*len(p['methods'])*p['cases_per_task'],24)
        text=(C.ROOT/'robotwin_root/script/eval_policy.py').read_text()
        self.assertEqual(text.count('now_ep_num=environment_scene_id(now_id)'),2)
        self.assertIn('episode_idx = scene_id(TASK_ENV.test_num)',text)

    def test_handover_waits_for_committed_episode(self):
        import wait_for_slot as W
        with tempfile.TemporaryDirectory() as tmp,patch.object(W.os,'killpg') as kill:
            root=Path(tmp);batch=root/'batch';batch.mkdir()
            W.handover(root,batch)
            kill.assert_not_called();self.assertFalse((batch/'HANDOVER.json').exists())

    def test_after_branch_no_longer_requires_teacher_observations(self):
        for arm in ('current165_then97','current97_then97'):
            policy=NS(planning_calls=4,_fork_case=dict(plan_index=2),_fork_env=NS(take_action_cnt=32),_fork=dict(progress_trace=[]))
            with patch.dict(os.environ,SR_TASK='click_alarmclock',SR_METHOD=arm),patch.object(F,'progress',return_value={'contact_count':0}):
                F.before(policy,{})
            self.assertEqual(policy._fork['progress_trace'][0]['plan_index'],4)

    def test_continuation_comparison_matches_same_states(self):
        from analyze import compare_continuations
        old=[dict(task='t',scene_id=0,branch_plan=3,rmse_gain=.1,high_minus_low_success=-1)]
        new=[dict(**old[0],continuation_budget=97)]
        self.assertEqual(compare_continuations(new,old)[0]['delta_success_shift'],0)
        new[0]['high_minus_low_success']=1
        self.assertEqual(compare_continuations(new,old)[0]['delta_success_shift'],2)
        new[0]['branch_plan']=4
        with self.assertRaises(AssertionError):compare_continuations(new,old)

if __name__=='__main__':unittest.main()
