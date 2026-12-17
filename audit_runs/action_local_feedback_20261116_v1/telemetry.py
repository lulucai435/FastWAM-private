"""Read-only local physics observations around unmodified RoboTwin actions.

No SAPIEN import is required here. The scene proxy advances exactly once then
observes, before the caller's native check_success. Contact is not a grasp label.
"""
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys

import numpy as np


TASK_ACTORS = {'handover_block': ('box', 'target_box'), 'hanging_mug': ('mug', 'rack')}


def jsonable(value):
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('Nonfinite physical observation')
    return value


def name_of(obj):
    return str(obj.get_name() if hasattr(obj, 'get_name') else getattr(obj, 'name', 'unnamed'))


def entity_of(obj):
    if hasattr(obj, 'actor'):
        obj = obj.actor
    return getattr(obj, 'entity', obj)


def entity_id(obj):
    obj = entity_of(obj)
    if hasattr(obj, 'get_per_scene_id'):
        return int(obj.get_per_scene_id())
    if hasattr(obj, 'per_scene_id'):
        return int(obj.per_scene_id)
    # Only for fake CPU objects; runtime SAPIEN entities expose per_scene_id.
    return id(obj)


def pose_of(obj):
    pose = obj.get_pose() if hasattr(obj, 'get_pose') else obj.pose
    return dict(p=jsonable(np.asarray(pose.p)), q=jsonable(np.asarray(pose.q)))


def optional_vector(obj, method, attribute):
    if hasattr(obj, method):
        return jsonable(np.asarray(getattr(obj, method)()))
    if hasattr(obj, attribute):
        return jsonable(np.asarray(getattr(obj, attribute)))
    return None


def rng_snapshot():
    py = random.getstate()
    npstate = np.random.get_state()
    result = dict(python_state=jsonable(py), numpy_state=jsonable(npstate),
                  python_sha256=hashlib.sha256(pickle.dumps(py, protocol=4)).hexdigest(),
                  numpy_sha256=hashlib.sha256(pickle.dumps(npstate, protocol=4)).hexdigest())
    torch = sys.modules.get('torch')
    if torch is not None:
        state = torch.get_rng_state().cpu().numpy()
        result['torch_cpu_sha256'] = hashlib.sha256(state.tobytes()).hexdigest()
        result['torch_cpu_state'] = state.tolist()
    return result


class ForwardProxy:
    def __init__(self, original):
        object.__setattr__(self, '_original', original)

    def __getattr__(self, name):
        return getattr(self._original, name)

    def __setattr__(self, name, value):
        if name.startswith('_'):
            object.__setattr__(self, name, value)
        else:
            setattr(self._original, name, value)


class SceneProxy(ForwardProxy):
    def __init__(self, original, recorder):
        super().__init__(original)
        self._recorder = recorder

    def step(self, *args, **kwargs):
        result = self._original.step(*args, **kwargs)
        self._recorder._after_physics_step()
        return result


class PlannerProxy(ForwardProxy):
    def __init__(self, original, recorder, side):
        super().__init__(original)
        self._recorder, self._side = recorder, side

    def TOPP(self, *args, **kwargs):
        entry = dict(side=self._side, raised=False, returned_zero_steps=False)
        try:
            result = self._original.TOPP(*args, **kwargs)
        except Exception as error:
            entry.update(raised=True, exception_type=type(error).__name__, exception_message=str(error))
            self._recorder._topp_event(entry)
            raise
        try:
            entry['trajectory_steps'] = int(np.asarray(result[1]).shape[0])
            entry['returned_zero_steps'] = entry['trajectory_steps'] == 0
        except (IndexError, TypeError):
            entry['trajectory_steps'] = None
        self._recorder._topp_event(entry)
        return result


class TelemetryRecorder:
    """Context manager plus begin_action/end_action around native take_action.

    Prefix actions are counted and logged, candidate actions get per-step states.
    snapshot() includes RNG for branch validation; trace states omit RNG arrays.
    """
    def __init__(self, env, task_name, output_dir=None):
        if task_name not in TASK_ACTORS:
            raise ValueError(('Unsupported telemetry task', task_name))
        self.env, self.task_name = env, task_name
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.scene = env.scene
        self.dt = float(self.scene.get_timestep())
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError(('Invalid physics timestep', self.dt))
        self.physics_steps = 0
        self.elapsed_s = 0.
        self.phase_steps = {}
        self.frames, self.actions = [], []
        self.current_action = None
        self._entered = False
        self._saved_planners = {}
        self._entities, self._descriptors = {}, {}
        self._register_entities()
        self.initial_state = None

    def _register(self, entity, key, roles=()):
        entity = entity_of(entity)
        ident = entity_id(entity)
        if ident not in self._entities:
            self._entities[ident] = entity
            self._descriptors[ident] = dict(key=key, name=name_of(entity), per_scene_id=ident, roles=[])
        descriptor = self._descriptors[ident]
        descriptor['roles'] = sorted(set(descriptor['roles']) | set(roles))
        return descriptor

    def _register_entities(self):
        object_attr, target_attr = TASK_ACTORS[self.task_name]
        self.object = getattr(self.env, object_attr)
        self.target = getattr(self.env, target_attr)
        self._register(self.object, 'object', ['object'])
        self._register(self.target, 'target', ['target'])
        if hasattr(self.env, 'table'):
            self._register(self.env.table, 'table', ['table'])
        robot = self.env.robot
        for side in ('left', 'right'):
            articulation = getattr(robot, side+'_entity')
            links = articulation.get_links()
            for i, link in enumerate(links):
                self._register(link, f'{side}_robot:{i}:{name_of(link)}', [side+'_robot'])
            gripper_names = set(getattr(robot, side+'_fix_gripper_name', []))
            gripper_entities = {entity_id(joint.child_link) for joint, *_ in getattr(robot, side+'_gripper')}
            for link in links:
                if entity_id(link) in gripper_entities or name_of(link) in gripper_names:
                    self._register(link, '', [side+'_gripper'])
        for i, entity in enumerate(self.scene.get_all_actors()):
            roles = ['ground'] if name_of(entity) == 'ground' else []
            self._register(entity, f'environment:{i}:{name_of(entity)}', roles)

    def _descriptor(self, entity):
        ident = entity_id(entity)
        if ident not in self._descriptors:
            # Any previously unseen runtime entity stays explicit, not a hand.
            self._register(entity, f'unregistered:{ident}:{name_of(entity)}')
        return dict(self._descriptors[ident])

    def _entity_state(self, entity):
        entity = entity_of(entity)
        result = dict(entity=self._descriptor(entity), pose=pose_of(entity), rigid_components=[])
        for component in entity.get_components():
            linear = optional_vector(component, 'get_linear_velocity', 'linear_velocity')
            angular = optional_vector(component, 'get_angular_velocity', 'angular_velocity')
            if linear is not None or angular is not None:
                result['rigid_components'].append(dict(type=type(component).__name__,
                    linear_velocity=linear, angular_velocity=angular,
                    linear_velocity_observed=linear is not None, angular_velocity_observed=angular is not None))
        return result

    def _robot_state(self, side):
        robot = self.env.robot
        articulation = getattr(robot, side+'_entity')
        active = articulation.get_active_joints()
        qpos, qvel = np.asarray(articulation.get_qpos()), np.asarray(articulation.get_qvel())
        if qpos.ndim != 1 or qvel.shape != qpos.shape or len(qpos) != len(active):
            raise ValueError('This telemetry joint mapping requires one DOF per active joint')
        joints = []
        for index, joint in enumerate(active):
            joints.append(dict(name=name_of(joint), active_index=index,
                drive_target=jsonable(np.asarray(joint.get_drive_target())),
                drive_velocity_target=optional_vector(joint, 'get_drive_velocity_target', 'drive_velocity_target')))
        gripper = []
        for joint, multiplier, offset in getattr(robot, side+'_gripper'):
            index = active.index(joint) if joint in active else None
            gripper.append(dict(name=name_of(joint), active_index=index,
                actual_qpos=float(qpos[index]) if index is not None else None,
                actual_qvel=float(qvel[index]) if index is not None else None,
                actual_observed=index is not None, multiplier=float(multiplier), offset=float(offset),
                child_entity=self._descriptor(joint.child_link),
                drive_target=jsonable(np.asarray(joint.get_drive_target()))))
        return dict(qpos=jsonable(qpos), qvel=jsonable(qvel), active_joints=joints, gripper_joints=gripper,
            qacc=optional_vector(articulation, 'get_qacc', 'qacc'),
            qf=optional_vector(articulation, 'get_qf', 'qf'),
            gripper_command=float(getattr(robot, 'get_'+side+'_gripper_val')()),
            tcp_world_pose=jsonable(getattr(robot, 'get_'+side+'_tcp_pose')()),
            root_pose=pose_of(articulation),
            root_linear_velocity=optional_vector(articulation, 'get_root_linear_velocity', 'root_linear_velocity'),
            root_angular_velocity=optional_vector(articulation, 'get_root_angular_velocity', 'root_angular_velocity'))

    def _contacts(self):
        contacts, partners, roles = [], {}, set()
        object_id = entity_id(self.object)
        for contact in self.scene.get_contacts():
            bodies = [self._descriptor(body.entity) for body in contact.bodies]
            points = []
            for point in contact.points:
                points.append(dict(position=jsonable(np.asarray(point.position)),
                    normal=optional_vector(point, 'get_normal', 'normal'),
                    impulse=optional_vector(point, 'get_impulse', 'impulse'),
                    separation=float(point.separation) if hasattr(point, 'separation') else None))
            contacts.append(dict(bodies=bodies, points=points))
            ids = [b['per_scene_id'] for b in bodies]
            if points and object_id in ids:
                other = bodies[1-ids.index(object_id)]
                partners[other['key']] = other
                roles.update(other['roles'])
        return contacts, [partners[k] for k in sorted(partners)], sorted(roles)

    def _geometry(self):
        if self.task_name == 'handover_block':
            obj = np.asarray(self.object.get_functional_point(0, 'pose').p)
            target = np.asarray(self.target.get_functional_point(1, 'pose').p)
            delta = obj-target
            geometric = bool(np.all(np.abs(delta[:2]) < .03) and abs(delta[2]) < .01)
        else:
            obj = np.asarray(self.object.get_functional_point(0)[:3])
            target = (np.asarray(self.target.get_pose().p)+np.asarray(self.target.get_functional_point(0)[:3]))/2
            delta = obj-target
            geometric = bool(np.all(np.abs(delta[:2]) < .02) and obj[2] > .86)
        command_open = bool(self.env.is_right_gripper_open())
        return dict(object_functional_point=jsonable(obj), target_reference_point=jsonable(target),
                    signed_delta_xyz=jsonable(delta), absolute_delta_xyz=jsonable(np.abs(delta)),
                    mug_height_margin_m=float(obj[2]-.86) if self.task_name=='hanging_mug' else None,
                    native_geometric_predicate=geometric, native_right_gripper_command_open=command_open,
                    native_success_predicate=geometric and command_open,
                    predicate_is_stability_label=False)

    def snapshot(self, include_rng=True):
        contacts, partners, roles = self._contacts()
        result = dict(task=self.task_name, physics_steps_since_attach=self.physics_steps,
            elapsed_s_since_attach=self.elapsed_s, timestep_s=float(self.scene.get_timestep()),
            object=self._entity_state(self.object), target=self._entity_state(self.target),
            all_rigid_actors=[self._entity_state(x) for x in self.scene.get_all_actors()],
            robot={s:self._robot_state(s) for s in ('left','right')},
            contacts=contacts, object_contact_partners=partners, object_contact_roles=roles,
            contacts_are_support_or_grasp_labels=False, goal=self._geometry(),
            python_state={k:jsonable(getattr(self.env,k)) for k in
                ('take_action_cnt','step_lim','eval_success','plan_success','table_z_bias','mug_id') if hasattr(self.env,k)})
        if include_rng:
            result['rng'] = rng_snapshot()
        return jsonable(result)

    def __enter__(self):
        if self._entered:
            raise RuntimeError('Recorder is already attached')
        self._entered=True
        try:
            self.initial_state=self.snapshot()
            self.env.scene=SceneProxy(self.scene,self)
            for side in ('left','right'):
                name=side+'_mplib_planner'
                if hasattr(self.env.robot,name):
                    planner=getattr(self.env.robot,name)
                    self._saved_planners[name]=planner
                    setattr(self.env.robot,name,PlannerProxy(planner,self,side))
        except Exception:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.env.scene=self.scene
        for name,planner in self._saved_planners.items():
            setattr(self.env.robot,name,planner)
        self._entered=False
        return False

    def begin_action(self, plan_index, action_index, phase='candidate'):
        if self.current_action is not None:
            raise RuntimeError('Previous action was not ended')
        self.current_action=dict(plan_index=int(plan_index), action_index=int(action_index),phase=str(phase),
            physics_start=self.physics_steps,time_start_s=self.elapsed_s,
            take_action_cnt_before=int(self.env.take_action_cnt),eval_success_before=bool(self.env.eval_success),topp=[])

    def _topp_event(self, event):
        if self.current_action is not None:
            self.current_action['topp'].append(event)

    def _after_physics_step(self):
        self.physics_steps+=1
        self.elapsed_s+=float(self.scene.get_timestep())
        phase=self.current_action['phase'] if self.current_action is not None else 'unscoped'
        self.phase_steps[phase]=self.phase_steps.get(phase,0)+1
        if phase=='candidate':
            state=self.snapshot(include_rng=False)
            state['action_context']={k:self.current_action[k] for k in ('plan_index','action_index','phase')}
            state['observation_position']='after_scene_step_before_native_success_check'
            self.frames.append(state)

    def end_action(self, error=None):
        if self.current_action is None:
            raise RuntimeError('No action is active')
        action=self.current_action
        action.update(physics_end=self.physics_steps,physics_steps=self.physics_steps-action['physics_start'],
            time_end_s=self.elapsed_s,duration_s=self.elapsed_s-action['time_start_s'],
            take_action_cnt_after=int(self.env.take_action_cnt),eval_success_after=bool(self.env.eval_success),
            error=None if error is None else dict(type=type(error).__name__,message=str(error)))
        action['native_action_started']=action['take_action_cnt_after']>action['take_action_cnt_before']
        action['native_noop']=not action['native_action_started'] and action['physics_steps']==0
        action['topp_fallback_observed']=any(x['raised'] or x['returned_zero_steps'] for x in action['topp'])
        if action['eval_success_after']:
            action['early_stop_reason']='native_eval_success'
        elif action['take_action_cnt_after']>=int(self.env.step_lim):
            action['early_stop_reason']='native_action_limit'
        else:
            action['early_stop_reason']=None
        self.actions.append(action)
        self.current_action=None
        return action

    def take_action(self, action, action_type='qpos', action_index=None, plan_index=-1, phase='candidate'):
        self.begin_action(plan_index,len(self.actions) if action_index is None else action_index,phase)
        try:
            result=self.env.take_action(action,action_type=action_type)
        except Exception as error:
            self.end_action(error)
            raise
        self.end_action()
        return result

    def summary(self):
        candidate=[a for a in self.actions if a['phase']=='candidate']
        return dict(schema_version=1,task=self.task_name,physics_steps=self.physics_steps,
            physics_steps_by_phase=self.phase_steps,elapsed_s_since_attach=self.elapsed_s,
            time_origin='recorder_attach_after_environment_setup',candidate_requested_actions=len(candidate),
            candidate_native_actions_started=sum(a['native_action_started'] for a in candidate),
            candidate_noop_actions=sum(a['native_noop'] for a in candidate),
            candidate_physics_steps=sum(a['physics_steps'] for a in candidate),
            candidate_duration_s=sum(a['duration_s'] for a in candidate),
            candidate_topp_fallback_actions=sum(a['topp_fallback_observed'] for a in candidate),
            detailed_frames=len(self.frames),raw_contact_points_saved=True,
            contacts_are_support_or_grasp_labels=False,quality_labels_created=0,
            known_entities=list(self._descriptors.values()))

    def write(self, output_dir=None):
        output=Path(output_dir) if output_dir is not None else self.output_dir
        if output is None:
            raise ValueError('An output directory is required')
        output.mkdir(parents=True,exist_ok=True)
        if self.current_action is not None:
            raise RuntimeError('Cannot finalize with unfinished action')
        for name,data in [('INITIAL_STATE.json',self.initial_state),('FINAL_STATE.json',self.snapshot()),
                          ('ACTIONS.json',self.actions),('SUMMARY.json',self.summary())]:
            (output/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        with gzip.open(output/'TRACE.jsonl.gz','wt') as stream:
            for frame in self.frames:
                stream.write(json.dumps(frame,ensure_ascii=False,allow_nan=False)+'\n')
        return self.summary()

    finish=write


LocalTelemetry=TelemetryRecorder
