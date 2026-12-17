"""Recorded-action analysis for all eleven rescued scenes. CPU only."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent
REPO=AUDIT.parent
STATS=REPO/'data/robotwin_h64_assets/release/robotwin_uncond_3cam_384_dataset_stats.json'
PAIRS=AUDIT/'rescue_trigger_discovery_20261119_v1/PAIRS.json'
JOINTS=list(range(6))+list(range(7,13))
SIDES={'left':(list(range(6)),6),'right':(list(range(7,13)),13)}


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=float)**2)))
def write(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


@lru_cache(None)
def normalizer(kind):
    stats=read(STATS)[kind]['default']
    mean=np.asarray(stats['global_mean'],dtype=np.float32)
    std=np.asarray(stats['global_std'],dtype=np.float32)
    scale=np.float32(1)/(std+np.float32(1e-8))
    offset=-mean/(std+np.float32(1e-8))
    return scale,offset


def denormalize(value,kind='action'):
    scale,offset=normalizer(kind)
    return (np.asarray(value,dtype=np.float32)-offset)/scale


def angle(a,b):
    a,b=np.asarray(a,dtype=float).ravel(),np.asarray(b,dtype=float).ravel()
    norm=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/norm) if norm>1e-12 else None


def crossings(sequence,threshold=.5):
    return [int(i+1) for i in range(1,len(sequence)) if sequence[i-1]>threshold and sequence[i]<=threshold]


def metrics(plan97,plan165):
    assert plan97['input_sha256']==plan165['input_sha256']
    assert (plan97['budget'],plan165['budget'])==(97,165)
    low,high=denormalize(plan97['action']),denormalize(plan165['action'])
    state=denormalize(plan97['proprio'],'state').reshape(14)
    delta=high[:8].astype(float)-low[:8].astype(float)
    motion=low[:8].astype(float)-state.astype(float)
    side_result={}
    for side,(j,g) in SIDES.items():
        dl=delta[:,j]
        gl,gh=np.clip(low[:,g],0,1),np.clip(high[:,g],0,1)
        motion_side=motion[:,j]
        norm2=float(np.sum(motion_side**2))
        projection=float(np.sum(dl*motion_side)/norm2) if norm2>1e-16 else None
        orth=dl-projection*motion_side if projection is not None else None
        side_result[side]=dict(
            joint_rms_deg=rms(dl)*180/np.pi,joint_max_abs_deg=float(np.max(np.abs(dl)))*180/np.pi,
            commanded_motion_rms_deg=rms(motion_side)*180/np.pi,
            signed_mean_joint_delta_deg=(np.mean(dl,axis=0)*180/np.pi).tolist(),
            delta_cosine_with_original_motion=angle(dl,motion_side),
            delta_projection_relative_to_original_motion=projection,
            orthogonal_delta_energy_fraction=float(np.sum(orth**2)/np.sum(dl**2)) if orth is not None and np.sum(dl**2)>0 else None,
            gripper_max_delta_percentage_points=float(np.max(np.abs(gh[:8]-gl[:8])))*100,
            gripper_signed_mean_delta_percentage_points=float(np.mean(gh[:8]-gl[:8]))*100,
            low_gripper_first8=gl[:8].tolist(),high_gripper_first8=gh[:8].tolist(),
            first8_gripper_command_range_low=[float(gl[:8].min()),float(gl[:8].max())],
            first8_gripper_command_range_high=[float(gh[:8].min()),float(gh[:8].max())],
            close_crossing_action_number1_low8=[x-1 for x in crossings(np.r_[np.clip(state[g],0,1),gl[:8]])],
            close_crossing_action_number1_high8=[x-1 for x in crossings(np.r_[np.clip(state[g],0,1),gh[:8]])],
            close_crossing_action_number1_low32=[x-1 for x in crossings(np.r_[np.clip(state[g],0,1),gl])],
            close_crossing_action_number1_high32=[x-1 for x in crossings(np.r_[np.clip(state[g],0,1),gh])],
        )
    active=max(side_result,key=lambda side:side_result[side]['commanded_motion_rms_deg'])
    e={side:float(np.sum(delta[:,indices]**2)) for side,(indices,_) in SIDES.items()}
    return dict(joint_rms_deg=rms(delta[:,JOINTS])*180/np.pi,
        joint_max_abs_deg=float(np.max(np.abs(delta[:,JOINTS])))*180/np.pi,
        normalized_rmse8=rms(np.asarray(plan165['action'])[:8]-np.asarray(plan97['action'])[:8]),
        active_arm_by_low_command_motion=active,
        active_arm_delta_energy_share=e[active]/sum(e.values()) if sum(e.values()) else None,
        sides=side_result)


def flatten_executed(episode):
    result=[]
    for i,plan in enumerate(episode['plans']):
        count=max(0,min(8,int(episode['steps'])-i*8))
        result.extend(denormalize(plan['action'])[:count].tolist())
    assert len(result)==episode['steps']
    return np.asarray(result)


def trajectory_command_summary(low,high,start):
    a,b=flatten_executed(low),flatten_executed(high)
    n=min(len(a),len(b));delta=b[:n]-a[:n]
    magnitude=np.sqrt(np.mean(delta[:,JOINTS]**2,axis=1))*180/np.pi
    first={}
    for threshold in (.5,1,5,10):
        found=np.flatnonzero(magnitude>threshold)
        first[str(threshold)]=int(found[0]+1) if len(found) else None
    grippers={}
    for side,(_,g) in SIDES.items():
        al,bl=np.clip(a[:,g],0,1),np.clip(b[:,g],0,1)
        xor=(al[:n]<=.5)!=(bl[:n]<=.5)
        disagreement=np.flatnonzero(xor)
        grippers[side]=dict(first_opposite_half_open_state_action1=int(disagreement[0]+1) if len(disagreement) else None,
            low_closing_crossings_action1=crossings(al),high_closing_crossings_action1=crossings(bl))
    return dict(compared_command_count=n,low_commands=len(a),high_commands=len(b),
        first_command_joint_rms_exceeds_degrees=first,gripper_trajectories=grippers,
        warning='After intervention these are different observed states and trajectories; differences are not same-state budget effects. Command index is not simulator time.')


def row_analysis(row):
    low,high=read(row['control_path']),read(row['intervention_path'])
    assert sha(row['control_path'])==row['control_sha256']
    assert sha(row['intervention_path'])==row['intervention_sha256']
    assert all(p['budget']==97 for p in low['plans'])
    start=row['plan_index0']
    for i in range(start):
        assert low['plans'][i]['input_sha256']==high['plans'][i]['input_sha256']
        assert low['plans'][i]['action_sha256']==high['plans'][i]['action_sha256']
    return dict(task=row['task'],source_root=row['source_root'],scene=row['canonical_scene_id'],
        scene_key=row['scene_key'],seed=row['scene_seed'],window_plan_numbers1=[i+1 for i in row['high_indices0']],
        label=row['label'],source_control=row['control_path'],source_intervention=row['intervention_path'],
        source_control_sha256=sha(row['control_path']),source_intervention_sha256=sha(row['intervention_path']),
        input_same_at_first_upgrade=True,first_upgrade_metrics=metrics(low['plans'][start],high['plans'][start]),
        trajectory_commands=trajectory_command_summary(low,high,start))


def choose_representatives(rows):
    rescued=defaultdict(list)
    for row in rows:
        if row['label']==1:rescued[row['scene_key']].append(row)
    chosen=[]
    for key,candidates in sorted(rescued.items()):
        # Preserve historical stage-trigger discovery p5, instead of replacing
        # it with another known successful p4 intervention in the same scene.
        if candidates[0]['task']=='handover_block' and candidates[0]['source_root']=='stage_timing_shift_20261118_v1':
            row=next(x for x in candidates if x['high_indices0']==[4])
        else:
            row=min(candidates,key=lambda r:(len(r['high_indices0']),r['plan_index0'],r['intervention_path']))
        chosen.append(row)
    assert len(chosen)==11 and len({r['task'] for r in chosen})==7
    return chosen


def new_contrast_rows():
    root=AUDIT/'rescue_timing_contrast_20261119_v1'
    document=read(root/'CASES.json')
    out=[]
    for task,cases in document['tasks'].items():
        for case in cases:
            path=root/'runs'/task/'search'/'episodes'/f"{case['case_id']:04d}.json"
            if not path.exists():continue
            episode=read(path); control=read(case['source_control']['path'])
            assert episode['case']==case
            assert sha(case['source_control']['path'])==case['source_control']['sha256']
            high=[i for i,p in enumerate(episode['plans']) if p['budget']==165]
            assert high==[case['start']]
            out.append(dict(task=task,source_root=root.name,canonical_scene_id=case['source_canonical_scene_id'],
                scene_key=f"{task}:{control['pair_sha256']}",scene_seed=episode['scene_seed'],
                control_path=case['source_control']['path'],control_sha256=case['source_control']['sha256'],
                intervention_path=str(path),intervention_sha256=sha(path),plan_index0=case['start'],
                high_indices0=high,label=int(episode['success'])-int(control['success'])))
    return out


def actual_tracking(row):
    episode=read(row['intervention_path'])
    plan=episode['plans'][row['plan_index0']]
    actual=plan.get('actual_arm_qpos')
    if not actual:return None
    target=denormalize(plan['proprio'],'state').reshape(14)
    result={}
    for side,(indices,_) in SIDES.items():
        value=np.asarray(actual[side],dtype=float)
        assert value.shape==(6,)
        delta=value-target[indices]
        result[side]=dict(rms_deg=rms(delta)*180/np.pi,max_abs_deg=float(np.max(np.abs(delta)))*180/np.pi)
    return dict(task=row['task'],source_scene=row['canonical_scene_id'],plan_number1=row['plan_index0']+1,
        label=row['label'],sides=result,
        meaning='Actual arm qpos minus last drive target before the upgrade. Observed execution deviation, not action candidate quality or estimated budget effect.')


def main():
    rows=read(PAIRS); selected=choose_representatives(rows)
    output=[row_analysis(r) for r in selected]
    # Single-upgrade outcome comparisons have an unambiguous common all97
    # continuation. Multi-plan rescue outcomes are not assigned to first delta.
    new_rows=new_contrast_rows()
    singles=[r for r in rows if len(r['high_indices0'])==1]+new_rows
    assert len({(r['scene_key'],tuple(r['high_indices0'])) for r in singles})==len(singles)
    comparisons=[row_analysis(r) for r in singles]
    tracking=[actual_tracking(r) for r in new_rows]
    groups={}
    for label in (-1,0,1):
        rr=[r for r in comparisons if r['label']==label]
        keys=('joint_rms_deg','active_arm_delta_energy_share')
        groups[str(label)]=dict(pairs=len(rr),scenes=len({r['scene_key'] for r in rr}),
            metrics={k:dict(median=float(np.median([r['first_upgrade_metrics'][k] for r in rr])),
                            minimum=min(r['first_upgrade_metrics'][k] for r in rr),
                            maximum=max(r['first_upgrade_metrics'][k] for r in rr)) for k in keys},
            gripper_crossing_changed_first8=sum(any(r['first_upgrade_metrics']['sides'][s]['close_crossing_action_number1_low8']!=r['first_upgrade_metrics']['sides'][s]['close_crossing_action_number1_high8'] for s in SIDES) for r in rr))
    cold=[r for r in output if r['window_plan_numbers1']==[1]]
    assert len(cold)==5
    # Validate native float32 conversion against previously audited source pairs.
    old=read(AUDIT/'rescue_action_distance_20261117_v1/ACTION_DIFFERENCES.json')
    native_checks=0
    for row in cold:
        prior=next(r for r in old['rows'] if r['task']==row['task'] and r['scene']==row['scene'] and r['outcome']=='rescue')
        assert abs(prior['metrics']['executed8']['joint12_rad']['rmse_deg']-row['first_upgrade_metrics']['joint_rms_deg'])<1e-10
        native_checks+=1
    low_path=AUDIT/'low97_rescue_20261112_v2/runs/handover_block/search/episodes/0002.json'
    high_path=AUDIT/'low97_rescue_20261112_v2/runs/handover_block/search/episodes/0010.json'
    l,h=read(low_path),read(high_path)
    assert not l['success'] and h['success'] and l['plans'][0]['action_sha256']==h['plans'][0]['action_sha256']
    conditional=dict(task='handover_block',scene=3,common_history=[165],compared_plan_number1=2,
                     low_path=str(low_path),high_path=str(high_path),metrics=metrics(l['plans'][1],h['plans'][1]),
                     explanation='The first165 action is identical in p1-only failure and p1-2 success. Extra p2 upgrade changes the outcome on an already165 prefix.')
    result=dict(scope='11 rescued scenes across7tasks; observed actions only, no GPU inference, no GT or trained selector',
        stats_path=str(STATS),stats_sha256=sha(STATS),pairs_sha256=sha(PAIRS),script_sha256=sha(__file__),
        normalization='Separate native float32 state/action z-score inverse; command0..1 clipped only for nominal gripper analysis',
        action_time='1-based high-level command number; TOPP interpolation makes physical duration variable',
        direction_meaning='Direction in12joint-command coordinates relative to old commanded target; not Cartesian grasp direction',
        representative_selection='One known successful minimum-width window per scene; for farhandover retain original acquire p5',
        cold_start_scene_count=5,cold_start_native_conversion_checks=native_checks,
        representatives=output,single_upgrade_comparisons=comparisons,comparison_groups=groups,
        new_timing_contrast_windows=len(new_rows),actual_tracking_new_windows=tracking,
        handover_conditional_second_step=conditional,
        limitations=['Same-state delta uses the high action and is diagnostic, not a free online signal.',
                    'For a multi-upgrade window the final success cannot be attributed solely to the first upgrade.',
                    'Proprio reports drive targets, not actual arm positions; motion direction here is desired motion.',
                    'No FK or fingertip displacement is inferred from joint-space angles.',
                    'Later trajectories diverge; equal command indices are a descriptive alignment, not same-state comparison.',
                    'Closing command threshold is not a physical grasp/contact event.'])
    write(ROOT/'action_geometry.json',result)
    lines=['# 全部11个救回场景的动作变化结构','',
        '比较首次升级当下相同输入的97/165前8动作；其余轨迹只作实际不同分支的描述。动作与状态分别反归一化，夹爪和关节分开。', '',
        '**已得到的结构结论：首次升级没有直接改变任何代表案例的关闭命令时刻（0.5阈值）；5个首次plan救回首先表现为微小连续动作调整。两个闹钟案例在成功前56条命令内，两分支关节差RMS始终低于0.5°且粗开闭状态一致。汉堡、瓶子、堆叠的夹爪时序差异则到后续命令才出现。**', '',
        '首次动作变化不总集中在较大运动侧，也不都沿原运动加速或减速；因此不能从这批记录推出统一的动作方向或夹爪时序修正规则。', '',
        '|任务/来源scene|升级窗口|左臂差RMS°|右臂差RMS°|较大计划运动侧（注1）|该侧差能量占比|前8闭合命令时刻改变|',
        '|---|---|---:|---:|---|---:|---|']
    for r in output:
        m=r['first_upgrade_metrics'];s=m['sides']
        changed=any(s[k]['close_crossing_action_number1_low8']!=s[k]['close_crossing_action_number1_high8'] for k in SIDES)
        lines.append(f"|{r['task']}/{r['source_root']}/s{r['scene']}|{r['window_plan_numbers1']}|{s['left']['joint_rms_deg']:.4f}|{s['right']['joint_rms_deg']:.4f}|{m['active_arm_by_low_command_motion']}|{m['active_arm_delta_energy_share']:.1%}|{'是' if changed else '否'}|")
    lines+=['','注1：指本次97动作相对当前命令目标运动更大的手臂，不是实际操作手或人工技能标签。', '',
        '## 首次plan即可救回的5场景','',
        '|任务/scene|关节变化与原运动方向余弦（注2）|夹爪最大变化，百分点|升级后首次两分支夹爪开闭状态不同（注3）|',
        '|---|---:|---:|---|']
    for r in cold:
        m=r['first_upgrade_metrics'];side=m['active_arm_by_low_command_motion'];s=m['sides'][side]
        firsts={k:v['first_opposite_half_open_state_action1'] for k,v in r['trajectory_commands']['gripper_trajectories'].items()}
        lines.append(f"|{r['task']}/s{r['scene']}|{s['delta_cosine_with_original_motion']:.4f}|{max(x['gripper_max_delta_percentage_points'] for x in m['sides'].values()):.4f}|{firsts}|")
    lines+=['','注2：是关节空间变化相对原期望运动的余弦，不是空间接触方向，也不能解释为动作质量。',
        '注3：按最终实际执行的命令序列，在0.5开合阈值上首次出现分支差别；是动作编号，不是物理时刻或抓取真值。后续输入已不同。', '',
        '## 单次升级对照（全部为真全97前缀）','',
        '|结局差label|点数/场景数|较大计划运动侧变化能量占比中位/范围|关节RMS°中位/范围|前8闭合时刻改变点数|',
        '|---|---:|---|---|---:|']
    for label,g in groups.items():
        e=g['metrics']['active_arm_delta_energy_share'];j=g['metrics']['joint_rms_deg']
        lines.append(f"|{label}|{g['pairs']}/{g['scenes']}|{e['median']:.3f} / {e['minimum']:.3f}–{e['maximum']:.3f}|{j['median']:.4f} / {j['minimum']:.4f}–{j['maximum']:.4f}|{g['gripper_crossing_changed_first8']}|")
    lines+=['','## 新补采的真实关节执行偏差','',
        '仅新补采27窗口记录了actual_arm_qpos。下表是升级前真实关节与上一驱动目标的差异，不是97/165动作差，也不把它当成已验证预算信号。', '',
        '|结果label|窗口数|左臂RMS°中位/范围|右臂RMS°中位/范围|','|---|---:|---|---|']
    for label in (-1,0,1):
        rr=[r for r in tracking if r and r['label']==label]
        vals=[]
        for side in SIDES:
            v=[r['sides'][side]['rms_deg'] for r in rr]
            vals.append(f"{np.median(v):.4f} / {min(v):.4f}–{max(v):.4f}" if v else '—')
        lines.append(f"|{label}|{len(rr)}|{vals[0]}|{vals[1]}|")
    lines+=['','## 解释边界','',
        '- 旧handover成功窗口是p1–2。p1-only失败与p1–2成功的第一步动作完全相同，不能将p1动作变化单独称为救回原因；第二步条件比较另存JSON。',
        '- 首次165产生的是轻微关节与夹爪命令调整。是否影响后续抓取要结合视频/物理事件，不能从这张动作表直接断言。',
        '- 相同输入的差量需要已算出的165动作；这是一份机制诊断，不是无需额外计算的在线选择信号。',
        '- 所有来源路径、SHA、逐臂有符号关节变化、夹爪完整前8目标、轨迹后续开闭时刻保存在action_geometry.json。']
    (ROOT/'action_geometry.md').write_text('\n'.join(lines)+'\n')
    for r in output:
        m=r['first_upgrade_metrics'];print(r['task'],r['scene'],r['window_plan_numbers1'],json.dumps(m,ensure_ascii=False))
    print('COMPARISON_GROUPS',json.dumps(groups,ensure_ascii=False))


if __name__=='__main__':main()
