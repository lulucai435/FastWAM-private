"""Exact pre-intervention replay, state pairing and read-only native task metrics."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from common import ROOT,case,teacher,read,sha,write,protocol,load_episode

def array(x):return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def array_sha(x):return hashlib.sha256(np.ascontiguousarray(array(x)).tobytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def progress(env,task):
    if task=='click_alarmclock':
        target=np.asarray(env.alarm.get_contact_point(0)[:3]);positions=env.get_gripper_actor_contact_position('046_alarm-clock')
        ds=[np.asarray(x)-target for x in positions]
        return dict(stage_success=bool(env.stage_success_tag),gripper_closed=bool(env.check_arm_function()),
            contact_count=len(ds),nearest_contact_distance=float(min(np.linalg.norm(d) for d in ds)) if ds else None,
            nearest_contact_linf=float(min(np.max(np.abs(d)) for d in ds)) if ds else None)
    d1=np.linalg.norm(env.tray.get_functional_point(0,'pose').p[:2]-env.hamburg.get_functional_point(0,'pose').p[:2])
    d2=np.linalg.norm(env.tray.get_functional_point(1,'pose').p[:2]-env.frenchfries.get_functional_point(0,'pose').p[:2])
    return dict(burger_target_xy_distance=float(d1),fries_target_xy_distance=float(d2),
        left_open=bool(env.is_left_gripper_open()),right_open=bool(env.is_right_gripper_open()),threshold=.08)
def snapshot(env,task,c):
    actors=[]
    for actor in env.scene.get_all_actors():
        row=dict(name=actor.get_name(),p=actor.get_pose().p.tolist(),q=actor.get_pose().q.tolist())
        for name in ('get_velocity','get_linear_velocity','get_angular_velocity'):
            if hasattr(actor,name):row[name]=getattr(actor,name)().tolist()
        actors.append(row)
    articulations=[]
    for a in env.scene.get_all_articulations():
        pose=a.get_root_pose()
        row=dict(name=a.get_name(),qpos=a.get_qpos().tolist(),qvel=a.get_qvel().tolist(),p=pose.p.tolist(),q=pose.q.tolist())
        for name in ('get_root_linear_velocity','get_root_angular_velocity'):
            if hasattr(a,name):row[name]=getattr(a,name)().tolist()
        articulations.append(row)
    return dict(actors=actors,articulations=articulations,steps=int(env.take_action_cnt),
        input_image_sha256=array_sha(c['input_image']),proprio_sha256=array_sha(c['proprio']),prompt=str(c['prompt']))

def start(policy,env,index):
    policy._fork_env=env;policy._fork_case=case(os.environ['SR_TASK'],index)
    policy._sr_router.case=policy._fork_case
    policy._fork=dict(case=policy._fork_case,branch_reached=False,prebranch_plan_checks=0,prebranch_action_checks=0,progress_trace=[])

def before(policy,c):
    index=policy.planning_calls;task=os.environ['SR_TASK'];method=os.environ['SR_METHOD'];case_=policy._fork_case
    on_teacher=index<=case_['plan_index']
    if on_teacher:
        assert index<case_['teacher_replans'],'Replay exceeded original teacher horizon'
        folder=Path(case_['data_folder']);fp=folder/f'{index:04d}.features.json';meta=read(fp);path=folder/f'{index:04d}.inputs.npz'
        assert sha(path)==meta['inputs_sha256']
        with np.load(path,allow_pickle=False) as saved:
            assert str(c['prompt'])==str(saved['prompt'].item())
            for key in ('input_image','proprio'):assert np.array_equal(array(c[key]),saved[key]),f'Input replay mismatch: {task}/{case_["case_id"]}/plan{index}/{key}'
        if index<=case_['plan_index']:policy._fork['prebranch_plan_checks']+=1
    metric=progress(policy._fork_env,task)
    policy._fork['progress_trace'].append(dict(plan_index=index,steps=int(policy._fork_env.take_action_cnt),**metric))
    if index==case_['plan_index']:
        state=snapshot(policy._fork_env,task,c);policy._fork.update(branch_snapshot=state,branch_snapshot_sha256=digest(state),branch_progress=metric)
        old=read(Path(protocol()['paired_continuation165_root'])/'runs'/task/'control165'/'forks'/f'{case_["case_id"]:04d}.json')
        assert policy._fork['branch_snapshot_sha256']==old['branch_snapshot_sha256'],'State differs across continuation experiments'
        if method=='current97_then97':
            high=load_episode(task,'current165_then97',case_['case_id']);assert high is not None
            assert policy._fork['branch_snapshot_sha256']==read(high['fork_path'])['branch_snapshot_sha256'],'Paired branch state mismatch'
    if index==case_['plan_index']+1:policy._fork['after_chunk_progress']=metric

def after(policy,result):
    index=policy.planning_calls;case_=policy._fork_case;method=os.environ['SR_METHOD'];task=os.environ['SR_TASK']
    if index<case_['plan_index'] or (method=='current165_then97' and index==case_['plan_index']):
        assert array_sha(result['action'])==teacher(task,case_['case_id'])['plans'][index]['action_sha256'],f'Teacher action replay mismatch: plan{index}'
        if index<case_['plan_index']:policy._fork['prebranch_action_checks']+=1
    if index==case_['plan_index']:
        outputs=policy._sr_router.branch_output;assert outputs is not None
        errors=[float(np.sqrt(np.mean((outputs[b][:8]-outputs[300][:8])**2,dtype=np.float64))) for b in (97,165)]
        assert np.allclose(errors,case_['errors'],rtol=0,atol=protocol()['label_replay_tolerance']),(errors,case_['errors'])
        old=read(Path(protocol()['paired_continuation165_root'])/'runs'/task/'control165'/'forks'/f'{case_["case_id"]:04d}.json')
        with np.load(old['actions_path'],allow_pickle=False) as saved:
            for b in (97,165,300):assert np.array_equal(outputs[b],saved[f'action{b}']),'Counterfactual action differs across continuation experiments'
        p=ROOT/'runs'/task/method/'forks'/f'{case_["case_id"]:04d}.actions.npz';p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**{f'action{b}':a for b,a in outputs.items()});f.flush();os.fsync(f.fileno())
        tmp.replace(p)
        delta=outputs[97][:8]-outputs[165][:8]
        policy._fork.update(branch_reached=True,measured_errors_rmse8=errors,measured_gain=errors[0]-errors[1],
            action_difference_rmse8=float(np.sqrt(np.mean(delta**2))),action_difference_per_joint_rms=np.sqrt(np.mean(delta**2,axis=0)).tolist(),
            actions_path=str(p),actions_sha256=sha(p))

def finish(policy,env,success):
    c=policy._fork_case;f=policy._fork;task=os.environ['SR_TASK'];method=os.environ['SR_METHOD']
    assert f['branch_reached'] and f['prebranch_plan_checks']==c['plan_index']+1 and f['prebranch_action_checks']==c['plan_index']
    f.update(final_progress=progress(env,task),final_steps=int(env.take_action_cnt),success=bool(success),
        manifest_sha256=sha(ROOT/'MANIFEST.json'),method=method,continuation_budget=97,branch_executed_steps=min(8,int(env.take_action_cnt)-8*c['plan_index']))
    p=ROOT/'runs'/task/method/'forks'/f'{c["case_id"]:04d}.json';write(p,f)
    return dict(fork_path=str(p),fork_sha256=sha(p))
