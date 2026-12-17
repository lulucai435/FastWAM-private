import gzip
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from telemetry import TelemetryRecorder, rng_snapshot


class Pose:
    def __init__(self,p=(0,0,.9)):
        self.p=np.array(p,dtype=float)
        self.q=np.array([1.,0,0,0])


class Entity:
    def __init__(self,name,ident,p=(0,0,.9),dynamic=False):
        self.name,self.per_scene_id,self.pose=name,ident,Pose(p)
        self.components=[NS(linear_velocity=np.zeros(3),angular_velocity=np.zeros(3))] if dynamic else []
    def get_name(self):return self.name
    def get_pose(self):return self.pose
    def get_components(self):return self.components


class Actor:
    def __init__(self,entity):self.actor=entity
    def get_pose(self):return self.actor.get_pose()
    def get_functional_point(self,index,ret='list'):
        pose=self.get_pose()
        return pose if ret=='pose' else list(pose.p)+list(pose.q)


class Joint:
    def __init__(self,name,link,drive=.7):
        self.name,self.child_link,self.drive=name,link,drive
    def get_name(self):return self.name
    def get_drive_target(self):return np.array([self.drive])
    def get_drive_velocity_target(self):return np.array([.05])


class Articulation:
    def __init__(self,link):
        self.link=link
        self.joints=[Joint('finger_joint',link)]
    def get_links(self):return [self.link]
    def get_active_joints(self):return self.joints
    def get_qpos(self):return np.array([.123])
    def get_qvel(self):return np.array([.456])
    def get_pose(self):return Pose()
    def get_root_linear_velocity(self):return np.zeros(3)
    def get_root_angular_velocity(self):return np.zeros(3)


class Planner:
    def __init__(self,mode='normal'):self.mode=mode
    def TOPP(self,*args,**kwargs):
        if self.mode=='raise':raise RuntimeError('native TOPP failed')
        return (None,np.empty((0 if self.mode=='zero' else 3,1)),None,None,None)


class Robot:
    def __init__(self):
        for side,ident in [('left',10),('right',11)]:
            entity=Articulation(Entity('same_finger_name',ident))
            setattr(self,side+'_entity',entity)
            setattr(self,side+'_gripper',[(entity.joints[0],1.,0.)])
            setattr(self,side+'_fix_gripper_name',[])
            setattr(self,side+'_mplib_planner',Planner())
    def get_left_gripper_val(self):return .8
    def get_right_gripper_val(self):return .9
    def get_left_tcp_pose(self):return [0,0,.8,1,0,0,0]
    def get_right_tcp_pose(self):return [0,0,.9,1,0,0,0]


class Scene:
    def __init__(self,env):
        self.env=env;self.dt=.004;self.steps=0;self.contacts=[]
    def get_timestep(self):return self.dt
    def get_all_actors(self):return [self.env.box.actor,self.env.target_box.actor,self.env.table.actor]
    def get_contacts(self):return self.contacts
    def step(self):
        self.steps+=1
        self.env.box.actor.pose.p[2]-=.001
        return 'native_result'


class Env:
    def __init__(self):
        self.box=Actor(Entity('box',1,dynamic=True));self.target_box=Actor(Entity('target_box',2))
        self.table=Actor(Entity('table',3,p=(0,0,.74)))
        self.robot=Robot();self.scene=Scene(self)
        self.take_action_cnt=0;self.step_lim=100;self.eval_success=False;self.plan_success=True
        self.native_checks=[]
    def is_right_gripper_open(self):return True
    def take_action(self,action,action_type='qpos'):
        if self.eval_success or self.take_action_cnt==self.step_lim:return None
        self.take_action_cnt+=1
        try:self.robot.left_mplib_planner.TOPP(action)
        except RuntimeError:pass
        for i in range(action['steps']):
            self.scene.step()
            self.native_checks.append(self.scene.steps)
            if action.get('success_at')==i+1:
                self.eval_success=True
                return 'success'
        return 'done'


def contact(a,b,points=True):
    point=NS(position=np.array([0,0,.9]),normal=np.array([0,0,1]),impulse=np.array([0,0,.02]),separation=-.001)
    return NS(bodies=[NS(entity=a),NS(entity=b)],points=[point] if points else [])


class TelemetryTests(unittest.TestCase):
    def test_observes_once_after_physics_before_native_success(self):
        env=Env();original=env.scene
        with TelemetryRecorder(env,'handover_block') as rec:
            self.assertEqual(rec.take_action({'steps':10,'success_at':2}), 'success')
            self.assertEqual(original.steps,2)
            self.assertEqual(len(rec.frames),2)
            self.assertEqual(env.native_checks,[1,2])
            self.assertFalse(rec.frames[-1]['python_state']['eval_success'])
            self.assertTrue(rec.actions[-1]['eval_success_after'])
            self.assertAlmostEqual(rec.frames[0]['object']['pose']['p'][2],.899)
            self.assertAlmostEqual(rec.frames[-1]['elapsed_s_since_attach'],.008)
        self.assertIs(env.scene,original)

    def test_actual_gripper_qpos_is_not_drive_or_command(self):
        rec=TelemetryRecorder(Env(),'handover_block')
        state=rec.snapshot()['robot']['left']
        self.assertEqual(state['gripper_joints'][0]['actual_qpos'],.123)
        self.assertEqual(state['gripper_joints'][0]['actual_qvel'],.456)
        self.assertEqual(state['gripper_joints'][0]['drive_target'],[.7])
        self.assertEqual(state['gripper_command'],.8)

    def test_contact_side_uses_entity_not_duplicate_names(self):
        env=Env();left=env.robot.left_entity.link;right=env.robot.right_entity.link
        env.scene.contacts=[contact(env.box.actor,right),contact(env.box.actor,left,False)]
        state=TelemetryRecorder(env,'handover_block').snapshot()
        self.assertIn('right_gripper',state['object_contact_roles'])
        self.assertNotIn('left_gripper',state['object_contact_roles'])
        self.assertEqual(len(state['contacts']),2)
        self.assertEqual(state['contacts'][0]['points'][0]['impulse'],[0,0,.02])
        self.assertFalse(state['contacts_are_support_or_grasp_labels'])

    def test_prefix_counted_without_detailed_trace(self):
        env=Env()
        with TelemetryRecorder(env,'handover_block') as rec:
            rec.take_action({'steps':3},phase='prefix',plan_index=0,action_index=0)
            rec.take_action({'steps':2},phase='candidate',plan_index=1,action_index=0)
            self.assertEqual(rec.physics_steps,5)
            self.assertEqual(len(rec.frames),2)
            self.assertEqual(rec.frames[0]['physics_steps_since_attach'],4)
            self.assertEqual(rec.summary()['candidate_physics_steps'],2)
            self.assertEqual(rec.summary()['physics_steps_by_phase'],{'prefix':3,'candidate':2})

    def test_early_success_makes_remaining_requested_actions_noop(self):
        env=Env()
        with TelemetryRecorder(env,'handover_block') as rec:
            for index in range(8):rec.take_action({'steps':3,'success_at':1},action_index=index)
            self.assertEqual(rec.summary()['candidate_requested_actions'],8)
            self.assertEqual(rec.summary()['candidate_native_actions_started'],1)
            self.assertEqual(rec.summary()['candidate_noop_actions'],7)
            self.assertEqual(rec.summary()['candidate_physics_steps'],1)

    def test_topp_exception_and_zero_steps_logged_without_behavior_change(self):
        for mode in ['raise','zero']:
            env=Env();env.robot.left_mplib_planner.mode=mode
            planner=env.robot.left_mplib_planner
            with TelemetryRecorder(env,'handover_block') as rec:
                self.assertEqual(rec.take_action({'steps':2}),'done')
                self.assertTrue(rec.actions[0]['topp_fallback_observed'])
                self.assertEqual(rec.actions[0]['topp'][0]['raised'],mode=='raise')
            self.assertIs(env.robot.left_mplib_planner,planner)

    def test_exception_restores_scene_and_planner(self):
        env=Env();scene=env.scene;planner=env.robot.left_mplib_planner
        with self.assertRaisesRegex(ValueError,'deliberate'):
            with TelemetryRecorder(env,'handover_block'):
                raise ValueError('deliberate')
        self.assertIs(env.scene,scene)
        self.assertIs(env.robot.left_mplib_planner,planner)

    def test_snapshot_does_not_consume_rng_or_step(self):
        env=Env();before=rng_snapshot()
        rec=TelemetryRecorder(env,'handover_block')
        a,b=rec.snapshot(),rec.snapshot()
        self.assertEqual(a,b)
        self.assertEqual(before,rng_snapshot())
        self.assertEqual(env.scene.steps,0)

    def test_variable_dt_integrated(self):
        env=Env()
        with TelemetryRecorder(env,'handover_block') as rec:
            rec.take_action({'steps':2})
            env.scene.dt=.01
            rec.take_action({'steps':3})
            self.assertAlmostEqual(rec.elapsed_s,.038)
            self.assertEqual(env.scene._original.dt,.01)

    def test_write_keeps_raw_trace_and_zero_created_quality_labels(self):
        env=Env()
        with tempfile.TemporaryDirectory() as directory:
            with TelemetryRecorder(env,'handover_block',directory) as rec:
                rec.take_action({'steps':2})
                rec.finish()
            root=Path(directory)
            frames=[json.loads(x) for x in gzip.open(root/'TRACE.jsonl.gz','rt')]
            self.assertEqual(len(frames),2)
            self.assertNotIn('rng',frames[0])
            self.assertIn('rng',json.loads((root/'INITIAL_STATE.json').read_text()))
            summary=json.loads((root/'SUMMARY.json').read_text())
            self.assertEqual(summary['quality_labels_created'],0)
            self.assertEqual(summary['candidate_physics_steps'],2)

    def test_geometric_success_uses_task_native_definition_without_calling_check(self):
        env=Env();env.box.actor.pose.p=np.array([.001,.002,.9]);env.target_box.actor.pose.p=np.array([0.,0.,.9])
        geom=TelemetryRecorder(env,'handover_block').snapshot()['goal']
        self.assertTrue(geom['native_success_predicate'])
        self.assertFalse(geom['predicate_is_stability_label'])
        env.mug=env.box;env.rack=env.target_box
        geom=TelemetryRecorder(env,'hanging_mug').snapshot()['goal']
        self.assertTrue(geom['native_success_predicate'])
        self.assertAlmostEqual(geom['mug_height_margin_m'],.04)


if __name__=='__main__':unittest.main()
