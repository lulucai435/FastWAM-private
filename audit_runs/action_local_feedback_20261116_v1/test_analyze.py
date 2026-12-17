import copy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import analyze as analysis
from test_telemetry import Env, contact
from telemetry import TelemetryRecorder


TOL=dict(position=1e-7,velocity=1e-6,quaternion=1e-7,contact=1e-6)


def fake_run(steps=3,early=False):
    env=Env()
    env.scene.contacts=[contact(env.box.actor,env.table.actor)]
    recorder=TelemetryRecorder(env,'handover_block')
    with recorder:
        pre=recorder.snapshot()
        for i in range(1 if early else 8):
            recorder.take_action(dict(steps=steps,success_at=1) if early else dict(steps=steps),
                                 plan_index=1,action_index=i,phase='candidate')
        post=recorder.snapshot()
    normalized=np.zeros((32,14),dtype=np.float32)
    denorm=np.ones((32,14),dtype=np.float32)
    receipt=dict(status='source_candidate8_physical_replay_complete',state_id='fake',arm='low',
        candidate_budget=97,requested_actions=8,
        execution=dict(requested_actions=8,executed_actions=1 if early else 8),
        source_action_sha256=hashlib.sha256(normalized.tobytes()).hexdigest(),
        denormalized_action_sha256=hashlib.sha256(denorm.tobytes()).hexdigest())
    return dict(pre=pre,post=post,trace=recorder.frames,actions=recorder.actions,
        summary=recorder.summary(),receipt=receipt,canonical={'exact':True},
        checks=[dict(image_exact=True,proprio_exact=True,prompt_exact=True) for _ in range(2)],
        normalized_action=normalized,denormalized_action=denorm,executed_prefix=denorm[:8].copy())


class AnalysisTests(unittest.TestCase):
    def test_identical_replay_passes_full_trace_and_data_checks(self):
        a=fake_run();b=copy.deepcopy(a)
        analysis.validate_run(a)
        result=analysis.compare_repeat(a,b,TOL)
        self.assertTrue(result['passed'])
        self.assertEqual(result['trace_frames_compared'],24)

    def test_process_entity_ids_and_contact_order_are_ignored(self):
        env=Env();env.scene.contacts=[contact(env.box.actor,env.robot.left_entity.link),
                                     contact(env.box.actor,env.table.actor)]
        a=TelemetryRecorder(env,'handover_block').snapshot();b=copy.deepcopy(a)
        def change(v):
            if isinstance(v,dict):
                if 'per_scene_id' in v:v['per_scene_id']+=1000
                for x in v.values():change(x)
            elif isinstance(v,list):
                for x in v:change(x)
        change(b)
        b['contacts'].reverse();b['all_rigid_actors'].reverse();b['object_contact_partners'].reverse()
        c=b['contacts'][0];c['bodies'].reverse()
        for p in c['points']:
            p['normal']=[-x for x in p['normal']]
            p['impulse']=[-x for x in p['impulse']]
        self.assertTrue(analysis.compare_states(a,b,TOL)['observed_fields_match'])

    def test_quaternion_sign_equivalence_in_actor_and_tcp(self):
        a=fake_run()['pre'];b=copy.deepcopy(a)
        b['object']['pose']['q']=[-x for x in b['object']['pose']['q']]
        b['robot']['left']['tcp_world_pose'][3:]=[-x for x in b['robot']['left']['tcp_world_pose'][3:]]
        self.assertTrue(analysis.compare_states(a,b,TOL)['observed_fields_match'])
        b['object']['pose']['q'][1]+=2e-7
        self.assertFalse(analysis.compare_states(a,b,TOL)['observed_fields_match'])

    def test_fixed_position_and_velocity_tolerances(self):
        a=fake_run()['pre'];b=copy.deepcopy(a)
        b['object']['pose']['p'][0]+=0.9e-7
        b['robot']['left']['qvel'][0]+=0.9e-6
        self.assertTrue(analysis.compare_states(a,b,TOL)['observed_fields_match'])
        b['object']['pose']['p'][0]+=0.2e-7
        self.assertFalse(analysis.compare_states(a,b,TOL)['observed_fields_match'])
        b=copy.deepcopy(a);b['robot']['left']['qvel'][0]+=1.1e-6
        self.assertFalse(analysis.compare_states(a,b,TOL)['observed_fields_match'])

    def test_rng_flags_and_semantic_contact_pairs_must_match(self):
        a=fake_run()['pre']
        for mutate in [lambda b:b['rng'].update(python_sha256='changed'),
                       lambda b:b['python_state'].update(eval_success=True),
                       lambda b:b['contacts'][0]['bodies'][1].update(key='wrong_entity')]:
            b=copy.deepcopy(a);mutate(b)
            self.assertFalse(analysis.compare_states(a,b,TOL)['observed_fields_match'])

    def test_force_and_acceleration_are_reported_without_new_tolerances(self):
        a=fake_run()['pre'];b=copy.deepcopy(a)
        b['contacts'][0]['points'][0]['impulse'][2]+=1e-3
        result=analysis.compare_states(a,b,TOL)
        self.assertTrue(result['observed_fields_match'])
        self.assertGreater(result['diagnostic_difference_count'],0)

    def test_one_bad_middle_frame_invalidates_repeat(self):
        a=fake_run();b=copy.deepcopy(a)
        b['trace'][10]['object']['pose']['p'][2]+=1e-4
        check=analysis.compare_repeat(a,b,TOL)
        self.assertFalse(check['passed'])
        self.assertEqual(check['trace_failed_frames'],1)

    def test_early_stop_separates_eight_requested_and_one_actual_call(self):
        run=fake_run(early=True);analysis.validate_run(run)
        summary=analysis.summarize_local(run)
        self.assertEqual(summary['requested_actions'],8)
        self.assertEqual(summary['take_action_calls'],1)
        self.assertEqual(summary['native_actions_started'],1)
        self.assertEqual(summary['physics_steps'],1)
        self.assertTrue(summary['native_success_at_end'])
        self.assertEqual(summary['early_stop_reasons'],['native_eval_success'])

    def test_contact_absence_is_unknown_when_role_not_registered(self):
        summary=analysis.summarize_local(fake_run())
        self.assertFalse(summary['raw_contacts']['ground']['observed'])
        self.assertIsNone(summary['raw_contacts']['ground']['start'])
        self.assertIsNone(summary['raw_contacts']['ground']['endpoint_sampled_time_fraction'])
        self.assertTrue(summary['raw_contacts']['table']['observed'])
        self.assertEqual(summary['raw_contacts']['table']['endpoint_sampled_time_fraction'],1.)
        self.assertEqual(summary['quality_labels_created'],0)

    def test_missing_velocity_remains_unknown(self):
        run=fake_run()
        for s in [run['pre']]+run['trace']+[run['post']]:
            s['object']['rigid_components']=[]
        summary=analysis.summarize_local(run)
        self.assertFalse(summary['speed']['fully_observed'])
        self.assertIsNone(summary['speed']['maximum_m_s'])

    def test_relative_tcp_translation_uses_tcp_frame_rotation(self):
        state=fake_run()['pre']
        state['object']['pose']['p']=[1,0,0]
        state['robot']['left']['tcp_world_pose']=[0,0,0,np.sqrt(.5),0,0,np.sqrt(.5)]
        np.testing.assert_allclose(analysis.relative_translation(state,'left'),[0,-1,0],atol=1e-15)

    def test_candidate_difference_against_repeat_is_descriptive_only(self):
        a=analysis.summarize_local(fake_run());b=copy.deepcopy(a);c=copy.deepcopy(a)
        b['height']['end_m']+=.01;c['height']['end_m']+=.001
        result=analysis.compare_metrics(a,b,c)['height/end_m']
        self.assertAlmostEqual(result['high_minus_low'],.01)
        self.assertAlmostEqual(result['repeated97_absolute_difference'],.001)
        self.assertTrue(result['candidate_difference_exceeds_observed_repeat_difference'])
        self.assertNotIn('quality',result)

    def test_contact_events_are_raw_and_time_weighted(self):
        run=fake_run(steps=1)
        role='left_gripper'
        run['trace'][0]['object_contact_roles'].append(role)
        run['trace'][1]['object_contact_roles'].append(role)
        summary=analysis.summarize_local(run)['raw_contacts'][role]
        self.assertAlmostEqual(summary['endpoint_sampled_time_fraction'],.25)
        self.assertEqual([e['event'] for e in summary['transitions']],['contact_enter','contact_exit'])

    def test_bad_trace_coverage_or_source_observation_is_rejected(self):
        a=fake_run();a['trace'].pop()
        with self.assertRaisesRegex(ValueError,'coverage'):analysis.validate_run(a)
        a=fake_run();a['checks'][0]['image_exact']=False
        with self.assertRaisesRegex(ValueError,'observation'):analysis.validate_run(a)

    def test_case_analysis_never_reads_historical_success_labels(self):
        low=fake_run();high=copy.deepcopy(low);high['receipt']['arm']='high'
        high['receipt']['candidate_budget']=165
        case=dict(state_id='fake',task='handover_block',scene=3,index=1,prefix_budget_sequence=[165],
                  low={'action_sha256':low['receipt']['source_action_sha256']},
                  high={'action_sha256':high['receipt']['source_action_sha256']})
        runs=dict(low0=low,high0=high,low1=copy.deepcopy(low))
        before=analysis.analyze_case(case,runs,TOL)
        case.update(low_success=False,high_success=True,delta_sr=1)
        after=analysis.analyze_case(case,runs,TOL)
        self.assertEqual(before,after)
        self.assertTrue(after['matched_reproducible_observed_physics'])
        self.assertIsNone(after['local_quality_label'])
        self.assertFalse(after['usable_as_quality_supervision'])

    def test_all_three_prestate_pairs_must_match(self):
        low=fake_run();high=copy.deepcopy(low);repeat=copy.deepcopy(low)
        high['receipt']['arm']='high'
        high['pre']['object']['pose']['p'][0]+=.8e-7
        repeat['pre']['object']['pose']['p'][0]-=.8e-7
        case=dict(state_id='fake',task='handover_block',scene=3,index=1,prefix_budget_sequence=[165],
                  low={'action_sha256':low['receipt']['source_action_sha256']},
                  high={'action_sha256':high['receipt']['source_action_sha256']})
        result=analysis.analyze_case(case,dict(low0=low,high0=high,low1=repeat),TOL)
        self.assertTrue(result['cross_budget_prestate']['observed_fields_match'])
        self.assertTrue(result['repeated97']['passed'])
        self.assertFalse(result['cross_budget_repeat_prestate']['observed_fields_match'])
        self.assertFalse(result['matched_reproducible_observed_physics'])

    def test_file_loader_checks_receipt_and_trace(self):
        run=fake_run()
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            for file,key in [('PRESTATE.json','pre'),('POSTSTATE.json','post'),('SUMMARY.json','summary'),
                             ('ACTIONS.json','actions'),('OBSERVATION_CHECKS.json','checks')]:
                analysis.write(p/file,run[key])
            analysis.write(p/'CANONICAL_CHECK.json',{'exact':True})
            with gzip.open(p/'TRACE.jsonl.gz','wt') as stream:
                for frame in run['trace']:stream.write(json.dumps(frame)+'\n')
            np.savez_compressed(p/'ACTIONS.npz',normalized=run['normalized_action'],
                                denormalized=run['denormalized_action'],executed_prefix=run['executed_prefix'])
            receipt=copy.deepcopy(run['receipt'])
            for file,key in [('PRESTATE.json','prestate_sha256'),('POSTSTATE.json','poststate_sha256'),
                             ('OBSERVATION_CHECKS.json','observation_checks_sha256')]:
                receipt[key]=analysis.sha(p/file)
            analysis.write(p/'COMPLETE.json',receipt)
            loaded=analysis.read_run(p)
            self.assertEqual(len(loaded['trace']),24)
            (p/'PRESTATE.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Receipt mismatch'):analysis.read_run(p)


if __name__=='__main__':
    unittest.main()
