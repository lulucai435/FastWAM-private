"""Predeclared, descriptive analysis of repeated recorded-action physics replays.

No historical rollout outcome enters these calculations. Raw contact is not a
grasp/support label; old source state identity remains limited by saved inputs.
"""
import argparse
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN_IDS = ('low0', 'high0', 'low1')
CONTACT_ROLES = ('left_gripper', 'right_gripper', 'table', 'target', 'ground')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def tolerances(protocol):
    p = protocol['midstate_checks']
    return dict(position=float(p['positions_qpos_drive_targets_maxabs']),
                velocity=float(p['linear_angular_velocities_qvel_maxabs']),
                quaternion=float(p['quaternion_sign_invariant_maxabs']),
                contact=float(p['contact_point_position_maxabs']))


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def descriptor(value):
    # per_scene_id is an implementation identity, not a cross-process identity.
    return {k: sorted(v) if k == 'roles' else v for k, v in value.items()
            if k != 'per_scene_id'}


def normalize_state(value):
    """Remove process IDs and canonicalize semantic multisets, preserving data."""
    if isinstance(value, list):
        return [normalize_state(x) for x in value]
    if not isinstance(value, dict):
        return value
    if {'key', 'roles', 'name'} <= set(value):
        return descriptor(value)
    out = {k: normalize_state(v) for k, v in value.items()}
    if 'all_rigid_actors' in out:
        out['all_rigid_actors'].sort(key=lambda x: x['entity']['key'])
    if 'object_contact_partners' in out:
        out['object_contact_partners'].sort(key=lambda x: x['key'])
    if 'object_contact_roles' in out:
        out['object_contact_roles'].sort()
    if 'contacts' in out:
        for c in out['contacts']:
            # If the physical API reverses the pair, normal/impulse orientations
            # are reversed too. These two vector fields remain diagnostic only.
            if len(c['bodies']) == 2 and c['bodies'][0]['key'] > c['bodies'][1]['key']:
                c['bodies'].reverse()
                for point in c['points']:
                    for key in ('normal', 'impulse'):
                        if point.get(key) is not None:
                            point[key] = [-x for x in point[key]]
            c['points'].sort(key=lambda x: tuple(x['position']))
        out['contacts'].sort(key=lambda c: (tuple(x['key'] for x in c['bodies']),
                                           len(c['points']),
                                           tuple(tuple(p['position']) for p in c['points'])))
    return out


def compare_states(left, right, tol):
    """Compare observed physical state; optional force fields are diagnostics."""
    if not finite(left) or not finite(right):
        raise ValueError('Nonfinite state cannot be declared matched')
    a, b = normalize_state(copy.deepcopy(left)), normalize_state(copy.deepcopy(right))
    failures, diagnostics, maximum = [], [], {}
    comparisons = 0

    def fail(path, reason, extra=None, diagnostic=False):
        record = dict(path='/'.join(map(str,path)), reason=reason)
        if extra:
            record.update(extra)
        (diagnostics if diagnostic else failures).append(record)

    def numeric(x, y, path, category, threshold):
        nonlocal comparisons
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.shape != y.shape:
            fail(path, 'shape_mismatch', dict(left_shape=list(x.shape), right_shape=list(y.shape)))
            return
        comparisons += x.size
        error = float(np.max(np.abs(x-y))) if x.size else 0.
        maximum[category] = max(maximum.get(category,0.), error)
        if error > threshold:
            fail(path, 'numeric_difference', dict(max_absolute_difference=error, tolerance=threshold),
                 diagnostic=category=='diagnostic_force_or_acceleration')

    def walk(x, y, path=()):
        nonlocal comparisons
        key = str(path[-1]) if path else ''
        if key == 'rng':
            comparisons += 1
            if x != y:
                fail(path, 'captured_rng_not_exact')
            return
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                fail(path, 'field_set_mismatch', dict(left_only=sorted(set(x)-set(y)),right_only=sorted(set(y)-set(x))))
            for k in sorted(set(x)&set(y)):
                walk(x[k], y[k], path+(k,))
            return
        if key == 'q' and isinstance(x,list) and isinstance(y,list) and len(x)==len(y)==4:
            xa,ya=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
            if np.max(np.abs(xa+ya))<np.max(np.abs(xa-ya)):
                ya=-ya
            numeric(xa,ya,path,'quaternion',tol['quaternion'])
            return
        if key == 'tcp_world_pose' and isinstance(x,list) and isinstance(y,list) and len(x)==len(y)==7:
            numeric(x[:3],y[:3],path+('position',),'position',tol['position'])
            walk(x[3:],y[3:],path+('q',))
            return
        if isinstance(x, list) and isinstance(y, list):
            if len(x)!=len(y):
                fail(path,'length_mismatch',dict(left_length=len(x),right_length=len(y)))
            for i,(xx,yy) in enumerate(zip(x,y)):
                walk(xx,yy,path+(i,))
            return
        if x is None or y is None or isinstance(x,(str,bool)) or isinstance(y,(str,bool)):
            comparisons += 1
            if type(x) is not type(y) or x != y:
                fail(path,'discrete_or_availability_mismatch',dict(left=x,right=y))
            return
        if isinstance(x,int) and isinstance(y,int):
            comparisons += 1
            if x != y:
                fail(path,'integer_not_exact',dict(left=x,right=y))
            return
        if isinstance(x,(int,float)) and isinstance(y,(int,float)):
            names = {str(v) for v in path}
            if names & {'qacc','qf','normal','impulse','separation'}:
                numeric(x,y,path,'diagnostic_force_or_acceleration',0.)
            elif names & {'elapsed_s_since_attach','timestep_s'}:
                numeric(x,y,path,'time',0.)
            elif 'contacts' in names and 'position' in names:
                numeric(x,y,path,'contact_position',tol['contact'])
            elif any('velocity' in name or 'qvel' in name for name in names):
                numeric(x,y,path,'velocity',tol['velocity'])
            else:
                numeric(x,y,path,'position_or_command',tol['position'])
            return
        comparisons += 1
        if x != y:
            fail(path,'value_mismatch')

    walk(a,b)
    return dict(observed_fields_match=not failures, failures=failures[:50], failure_count=len(failures),
                diagnostic_differences=diagnostics[:20], diagnostic_difference_count=len(diagnostics),
                maximum_absolute_differences=maximum, comparisons=int(comparisons),
                ignored_identity_fields=['per_scene_id'],
                diagnostic_only_fields=['qacc','qf','contact normal','contact impulse','contact separation'])


def object_velocity(state):
    components=state['object']['rigid_components']
    values=[c.get('linear_velocity') for c in components if c.get('linear_velocity') is not None]
    return np.asarray(values[0],dtype=float) if len(values)==1 else None


def quat_matrix(quat):
    q=np.asarray(quat,dtype=float)
    norm=float(np.linalg.norm(q))
    if q.shape!=(4,) or norm==0 or not np.isfinite(q).all():
        return None
    w,x,y,z=q/norm
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def relative_translation(state,side):
    tcp=state['robot'][side].get('tcp_world_pose')
    if tcp is None or len(tcp)!=7:
        return None
    rotation=quat_matrix(tcp[3:])
    if rotation is None:
        return None
    return rotation.T@(np.asarray(state['object']['pose']['p'])-np.asarray(tcp[:3]))


def summarize_local(run):
    pre,post,trace,summary=run['pre'],run['post'],run['trace'],run['summary']
    states=[pre]+trace+[post]
    heights=np.asarray([s['object']['pose']['p'][2] for s in states],dtype=float)
    known_roles={role for entity in summary['known_entities'] for role in entity['roles']}
    duration=float(summary['candidate_duration_s'])
    contact={}
    for role in CONTACT_ROLES:
        observed=role in known_roles
        values=[role in s['object_contact_roles'] for s in states] if observed else None
        transitions=[]
        if observed:
            for i in range(1,len(states)):
                if values[i]!=values[i-1]:
                    transitions.append(dict(physics_step=states[i]['physics_steps_since_attach'],
                        time_from_candidate_s=states[i]['elapsed_s_since_attach']-pre['elapsed_s_since_attach'],
                        event='contact_enter' if values[i] else 'contact_exit'))
        fraction=(sum(s['timestep_s'] for s in trace if role in s['object_contact_roles'])/duration
                  if observed and duration>0 else None)
        contact[role]=dict(observed=observed,start=values[0] if observed else None,end=values[-1] if observed else None,
                           endpoint_sampled_time_fraction=fraction,transitions=transitions,
                           interpretation='raw contact with this role; not verified load-bearing or grasp')
    velocities=[object_velocity(s) for s in states]
    observed_velocities=[v for v in velocities if v is not None]
    speed=dict(observed_frames=len(observed_velocities),total_frames=len(states),
               fully_observed=len(observed_velocities)==len(states),
               start_m_s=float(np.linalg.norm(velocities[0])) if velocities[0] is not None else None,
               end_m_s=float(np.linalg.norm(velocities[-1])) if velocities[-1] is not None else None,
               maximum_m_s=max((float(np.linalg.norm(v)) for v in observed_velocities),default=None),
               minimum_vertical_m_s=min((float(v[2]) for v in observed_velocities),default=None))
    relative={}
    for side in ('left','right'):
        poses=[relative_translation(s,side) for s in states]
        observed=all(p is not None for p in poses)
        drift=[float(np.linalg.norm(p-poses[0])) for p in poses] if observed else None
        contacting=[drift[i] for i,s in enumerate(states) if side+'_gripper' in s['object_contact_roles']] if observed else []
        relative[side]=dict(observed=observed,
            end_change_m=drift[-1] if observed else None,
            maximum_change_m=max(drift) if observed else None,
            maximum_change_during_raw_contact_m=max(contacting) if contacting else None,
            contact_condition_observed=bool(contacting),
            interpretation='Object translation in TCP frame relative to prestate; not a grasp/slip verdict')
    goal_start=np.asarray(pre['goal']['signed_delta_xyz'],dtype=float)
    goal_end=np.asarray(post['goal']['signed_delta_xyz'],dtype=float)
    candidate_actions=[a for a in run['actions'] if a['phase']=='candidate']
    return dict(requested_actions=int(run['receipt']['requested_actions']),
        take_action_calls=int(summary['candidate_requested_actions']),
        native_actions_started=int(summary['candidate_native_actions_started']),
        physics_steps=int(summary['candidate_physics_steps']),duration_s=duration,
        topp_fallback_actions=int(summary['candidate_topp_fallback_actions']),
        early_stop_reasons=sorted({a['early_stop_reason'] for a in candidate_actions if a['early_stop_reason']}),
        native_success_at_end=bool(post['python_state']['eval_success']),
        height=dict(start_m=float(heights[0]),end_m=float(heights[-1]),minimum_m=float(heights.min()),
                    maximum_m=float(heights.max()),change_m=float(heights[-1]-heights[0]),
                    maximum_downward_excursion_from_pre_m=float(max(0.,heights[0]-heights.min()))),
        speed=speed,raw_contacts=contact,
        no_raw_contact_time_fraction=(sum(s['timestep_s'] for s in trace if not s['object_contact_partners'])/duration
                                     if duration>0 else None),
        goal=dict(start_signed_xyz_m=goal_start.tolist(),end_signed_xyz_m=goal_end.tolist(),
            change_signed_xyz_m=(goal_end-goal_start).tolist(),
            start_absolute_xyz_m=np.abs(goal_start).tolist(),end_absolute_xyz_m=np.abs(goal_end).tolist(),
            native_geometry_start=pre['goal']['native_geometric_predicate'],
            native_geometry_end=post['goal']['native_geometric_predicate'],
            native_right_command_open_end=post['goal']['native_right_gripper_command_open'],
            stability_after_native_early_stop_observed=False),
        object_relative_tcp_translation=relative,
        quality_labels_created=0,
        semantic_quality=dict(grasp='unknown: contacts alone do not establish load-bearing grasp',
            support_transfer='unknown: role transitions alone do not establish successful transfer',
            drop='unknown: height/contact traces require stage-specific physical interpretation'))


def scalar_metrics(summary):
    output={}
    def visit(value,path=()):
        if isinstance(value,dict):
            for k,v in value.items():
                if k not in ('transitions','interpretation','semantic_quality'):
                    visit(v,path+(k,))
        elif isinstance(value,list):
            for i,v in enumerate(value):visit(v,path+(str(i),))
        elif isinstance(value,(int,float)) and not isinstance(value,bool):
            if path[-1] not in ('quality_labels_created','requested_actions','total_frames','observed_frames'):
                output['/'.join(path)]=float(value)
    visit(summary)
    return output


def compare_metrics(low,high,repeat):
    a,b,c=map(scalar_metrics,(low,high,repeat)); result={}
    for key in sorted(set(a)&set(b)&set(c)):
        difference=b[key]-a[key];noise=abs(c[key]-a[key])
        result[key]=dict(low97=a[key],high165=b[key],repeat97=c[key],
            high_minus_low=difference,absolute_candidate_difference=abs(difference),
            repeated97_absolute_difference=noise,
            candidate_difference_exceeds_observed_repeat_difference=abs(difference)>noise)
    return result


def read_run(path):
    path=Path(path); receipt=read(path/'COMPLETE.json')
    if receipt['status']!='source_candidate8_physical_replay_complete':
        raise ValueError(('Not a completed candidate replay',str(path)))
    for file,field in [('PRESTATE.json','prestate_sha256'),('POSTSTATE.json','poststate_sha256'),
                       ('OBSERVATION_CHECKS.json','observation_checks_sha256')]:
        if sha(path/file)!=receipt[field]:raise ValueError(('Receipt mismatch',str(path/file)))
    files=['COMPLETE.json','PRESTATE.json','POSTSTATE.json','SUMMARY.json','ACTIONS.json',
           'TRACE.jsonl.gz','ACTIONS.npz','OBSERVATION_CHECKS.json','CANONICAL_CHECK.json']
    result=dict(receipt=receipt,pre=read(path/'PRESTATE.json'),post=read(path/'POSTSTATE.json'),
        summary=read(path/'SUMMARY.json'),actions=read(path/'ACTIONS.json'),
        checks=read(path/'OBSERVATION_CHECKS.json'),
        canonical=read(path/'CANONICAL_CHECK.json'),
        trace=[json.loads(line) for line in gzip.open(path/'TRACE.jsonl.gz','rt')],
        source_files={str(path/f):sha(path/f) for f in files})
    with np.load(path/'ACTIONS.npz',allow_pickle=False) as data:
        result['normalized_action']=data['normalized'].copy()
        result['denormalized_action']=data['denormalized'].copy()
        result['executed_prefix']=data['executed_prefix'].copy()
    validate_run(result)
    return result


def validate_run(run):
    summary,receipt,trace=run['summary'],run['receipt'],run['trace']
    if not finite({k:v for k,v in run.items() if k not in ('normalized_action','denormalized_action','executed_prefix')}):
        raise ValueError('Nonfinite physical trace')
    for key in ('normalized_action','denormalized_action'):
        if run[key].shape!=(32,14) or not np.isfinite(run[key]).all():raise ValueError('Wrong source action shape/value')
    if not np.array_equal(run['executed_prefix'],run['denormalized_action'][:8]):
        raise ValueError('Execution prefix differs from native denormalized candidate')
    expected_hash=hashlib.sha256(np.ascontiguousarray(run['normalized_action'],dtype=np.float32).tobytes()).hexdigest()
    if expected_hash!=receipt['source_action_sha256']:raise ValueError('Candidate action hash mismatch')
    denorm_hash=hashlib.sha256(np.ascontiguousarray(run['denormalized_action']).tobytes()).hexdigest()
    if denorm_hash!=receipt['denormalized_action_sha256']:raise ValueError('Denormalized action hash mismatch')
    if receipt['requested_actions']!=8 or receipt['execution']['requested_actions']!=8:
        raise ValueError('Unexpected candidate request count')
    actions=[a for a in run['actions'] if a['phase']=='candidate']
    started=sum(a['native_action_started'] for a in actions)
    if not (len(actions)==summary['candidate_requested_actions'] and
            started==summary['candidate_native_actions_started']==receipt['execution']['executed_actions']):
        raise ValueError('Candidate call/start count mismatch')
    if not (len(trace)==summary['detailed_frames']==summary['candidate_physics_steps']==sum(a['physics_steps'] for a in actions)):
        raise ValueError('Physical trace coverage mismatch')
    if run['post']['physics_steps_since_attach']-run['pre']['physics_steps_since_attach']!=len(trace):
        raise ValueError('Candidate pre/post physical step count mismatch')
    expected_indices=list(range(run['pre']['physics_steps_since_attach']+1,run['post']['physics_steps_since_attach']+1))
    if [s['physics_steps_since_attach'] for s in trace]!=expected_indices:
        raise ValueError('Missing or duplicated physical frame')
    if any(s.get('action_context',{}).get('phase')!='candidate' for s in trace):
        raise ValueError('Non-candidate trace included')
    if not run['canonical'].get('exact'):
        raise ValueError('Canonical source scene not exact')
    if len(run['checks'])<2 or not all(c['image_exact'] and c['proprio_exact'] and c['prompt_exact'] for c in run['checks']):
        raise ValueError('Source observation not matched')
    seconds=sum(s['timestep_s'] for s in trace)
    if not math.isclose(seconds,summary['candidate_duration_s'],rel_tol=0.,abs_tol=1e-9):
        raise ValueError('Physical time integration mismatch')
    if summary['quality_labels_created']!=0 or summary['contacts_are_support_or_grasp_labels']:
        raise ValueError('Collector supplied unsupported quality labels')


def compare_repeat(a,b,tol):
    pre=compare_states(a['pre'],b['pre'],tol);post=compare_states(a['post'],b['post'],tol)
    actions_equal=a['actions']==b['actions']
    arrays_equal=all(np.array_equal(a[key],b[key]) for key in ('normalized_action','denormalized_action','executed_prefix'))
    length_equal=len(a['trace'])==len(b['trace'])
    trace_failures=[]; maxima={};diagnostic_count=0
    for index,(left,right) in enumerate(zip(a['trace'],b['trace'])):
        check=compare_states(left,right,tol)
        for key,value in check['maximum_absolute_differences'].items():
            maxima[key]=max(maxima.get(key,0.),value)
        diagnostic_count+=check['diagnostic_difference_count']
        if not check['observed_fields_match']:
            trace_failures.append(dict(frame=index,physics_step=left['physics_steps_since_attach'],
                                       failures=check['failures'],failure_count=check['failure_count']))
    match=pre['observed_fields_match'] and post['observed_fields_match'] and arrays_equal and actions_equal and length_equal and not trace_failures
    return dict(passed=bool(match),prestate=pre,poststate=post,actions_exact=actions_equal,
        candidate_arrays_exact=arrays_equal,trace_lengths_equal=length_equal,
        trace_frames_compared=min(len(a['trace']),len(b['trace'])),
        trace_failed_frames=len(trace_failures),trace_first_failures=trace_failures[:5],
        trace_maximum_absolute_differences=maxima,trace_diagnostic_difference_count=diagnostic_count)


def analyze_case(case,runs,tol):
    for name,run in runs.items():
        receipt=run['receipt'];arm='high' if name=='high0' else 'low'
        if receipt['state_id']!=case['state_id'] or receipt['arm']!=arm:
            raise ValueError('Wrong branch/state binding')
        if receipt['source_action_sha256']!=case[arm]['action_sha256']:
            raise ValueError('Wrong actual source candidate')
    cross=compare_states(runs['low0']['pre'],runs['high0']['pre'],tol)
    cross_repeat=compare_states(runs['low1']['pre'],runs['high0']['pre'],tol)
    repeated=compare_repeat(runs['low0'],runs['low1'],tol)
    summaries={name:summarize_local(run) for name,run in runs.items()}
    valid=cross['observed_fields_match'] and cross_repeat['observed_fields_match'] and repeated['passed']
    return dict(state_id=case['state_id'],task=case['task'],scene=case['scene'],plan_index=case['index'],
        prefix_budgets=case['prefix_budget_sequence'],prior165=any(x==165 for x in case['prefix_budget_sequence']),
        cross_budget_prestate=cross,cross_budget_repeat_prestate=cross_repeat,
        repeated97=repeated,matched_reproducible_observed_physics=bool(valid),
        metrics=summaries,candidate_vs_repeated97=compare_metrics(summaries['low0'],summaries['high0'],summaries['low1']),
        local_quality_label=None,local_quality_status='unknown: descriptive local physics only',
        usable_as_quality_supervision=False,
        interpretation='Physical matching is necessary; no automatic good/bad label or final SR transfer')


def seal_analysis(root=ROOT):
    root=Path(root); path=root/'ANALYSIS_MANIFEST.json'
    if path.exists():
        manifest=read(path)
    else:
        dependencies=[root/name for name in ('analyze.py','test_analyze.py','PROTOCOL.json','SOURCE_CASES.json',
                       'telemetry.py','collect.py','replay_support.py','MANIFEST.json')]
        manifest=dict(stage='fixed_local_feedback_descriptive_analysis',frozen_unix=time.time(),
            data_results_read_before_seal=False,files={str(p.resolve()):sha(p) for p in dependencies},
            no_historical_outcome_labels_used=True,
            rules='Strict observed prestate/repeated trace consistency; raw continuous/event summaries; no training/quality threshold search')
        write(path,manifest)
    for name,digest in manifest['files'].items():
        if sha(name)!=digest:raise ValueError(('Analysis dependency changed',name))
    return manifest


def analyze(root=ROOT):
    root=Path(root); protocol=read(root/'PROTOCOL.json');document=read(root/'SOURCE_CASES.json')
    tol=tolerances(protocol); rows=[]; source_files={}
    for case in document['rows']:
        runs={name:read_run(root/'runs'/case['state_id']/name) for name in RUN_IDS}
        for run in runs.values():
            if run['receipt']['source_cases_sha256']!=sha(root/'SOURCE_CASES.json'):
                raise ValueError('Source case document changed')
            if run['receipt']['manifest_sha256']!=sha(root/'MANIFEST.json'):
                raise ValueError('Collection manifest mismatch')
            source_files.update(run['source_files'])
        row=analyze_case(case,runs,tol);rows.append(row)
        print('LOCAL_ANALYSIS_STATE',case['state_id'],row['matched_reproducible_observed_physics'],flush=True)
    availability={role:dict(observed_runs=sum(r['metrics'][name]['raw_contacts'][role]['observed'] for r in rows for name in RUN_IDS),
                           total_runs=len(rows)*len(RUN_IDS)) for role in CONTACT_ROLES}
    result=dict(scope='Three selected development states, nine short physical replays; not new rollout SR',
        states=len(rows),short_replays=len(rows)*len(RUN_IDS),
        matched_reproducible_states=sum(r['matched_reproducible_observed_physics'] for r in rows),
        created_quality_labels=0,quality_semantics_unknown_states=len(rows),new_wam_inferences=0,
        contact_role_availability=availability,source_files=source_files,
        analysis_manifest_sha256=sha(root/'ANALYSIS_MANIFEST.json'),tolerances=tol,rows=rows,
        conclusions=dict(physical_repeatability='See per-state comparisons',
            quality_supervision_ready=False,dynamic_budget_benefit_established=False,
            no_contact_or_target_distance_is_not_automatically_bad=True,
            old_source_hidden_physics_identity_not_proven=True,
            one_low_repeat_is_not_a_noise_distribution_or_significance_test=True))
    output=root/'results';write(output/'RESULTS.json',result)
    report=['# 候选前8动作的局部物理反馈', '',
        f"完成 {len(rows)} 个已有开发状态、{len(rows)*3} 次短重放；物理匹配及重复性通过 {result['matched_reproducible_states']}/{len(rows)}。未训练评分器、未新增完整 rollout SR，生成质量标签 0 个。", '',
        '计算规则在读取结果前由 ANALYSIS_MANIFEST.json 固定。每个状态比较 low0/high0 的分支前物理量，及 low0/low1 的完整逐物理步轨迹和结束状态。跨进程实体编号不比较；语义实体、接触对、计数、flags、RNG 严格核对。', '',
        '|状态|分支前匹配|重复97通过|97/165物理秒|97/165执行动作|97/165最低物体高度m|97/165最终目标xyz绝对误差m|',
        '|---|---|---|---|---|---|---|']
    for r in rows:
        a,b=r['metrics']['low0'],r['metrics']['high0']
        report.append(f"|{r['task']} s{r['scene']} p{r['plan_index']}|{r['cross_budget_prestate']['observed_fields_match']}|{r['repeated97']['passed']}|{a['duration_s']:.4f}/{b['duration_s']:.4f}|{a['native_actions_started']}/{b['native_actions_started']}|{a['height']['minimum_m']:.6f}/{b['height']['minimum_m']:.6f}|{a['goal']['end_absolute_xyz_m']}/{b['goal']['end_absolute_xyz_m']}|")
    report+=['', '## 原始接触记录', '',
        '以下只表示真实 contact point 对应的实体接触，不等于抓持、承重支撑或交接成功。时间比例按每个物理步结束时的接触状态乘该步 dt 汇总；不同候选实际时长可不同。未识别对应实体角色时为 unknown，不能补为零。', '',
        '|状态/分支|左夹爪 首→末 /时间占比|右夹爪 首→末 /时间占比|桌面 首→末 /时间占比|目标 首→末 /时间占比|',
        '|---|---|---|---|---|']
    def cell(metric):
        if not metric['observed']:return 'unknown'
        f=metric['endpoint_sampled_time_fraction']
        return f"{int(metric['start'])}→{int(metric['end'])} / {f:.4f}" if f is not None else f"{int(metric['start'])}→{int(metric['end'])} / unknown"
    for r in rows:
        for name in RUN_IDS:
            c=r['metrics'][name]['raw_contacts']
            report.append('|'+f"{r['task']} s{r['scene']} p{r['plan_index']} {name}"+'|'+'|'.join(cell(c[k]) for k in CONTACT_ROLES[:4])+'|')
    report+=['', '## 差异及解释边界', '',
        'RESULTS.json 中每个连续量同时报告 high−low、|high−low| 和 |low1−low0|。仅作描述比较，不把一次重复视作噪声分布、置信区间或统计显著性检验；数值差异也不自动表示更好。', '',
        '实际抓持/滑移、支撑转移和掉落的质量语义目前均标 unknown。对象相对 TCP 位移使用 TCP 旋转后的坐标计算，但未建立抓持时它不是滑移量。目标距离变化不能作为通用质量标签；mug 的有效中间放置/松手不得直接判坏。', '',
        '原生 success 可使执行少于8步，requested_actions=8 来自 COMPLETE；SUMMARY 同名 candidate_requested_actions 是实际调用次数。结束后没有补 settle，不证明持续挂稳。', '',
        '旧数据缺少原始中途完整物理/求解器状态。本轮来源观测匹配与重放之间的完整可观测物理对齐，仍不能证明旧隐藏物理状态逐位相同。历史最终 SR 未用于计算局部量或贴局部标签。', '',
        '来源文件哈希、每个匹配失败路径、原始接触事件时刻、速度与目标几何、相对 TCP 位移及可用性均保存在 RESULTS.json。']
    (output/'REPORT_ZH.md').write_text('\n'.join(report)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal-only',action='store_true')
    args=parser.parse_args()
    seal_analysis()
    if not args.seal_only:
        analyze()
