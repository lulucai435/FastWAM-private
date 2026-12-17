"""CPU analysis of recorded, actually executed source97/source165 candidates.

This does not regenerate WAM actions and does not treat165 as ground truth.
"""
import ast
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
CASES = ROOT.parent/'action_quality_gate_20261115_v1/CASES.json'
STATS = REPO/'data/robotwin_h64_assets/release/robotwin_uncond_3cam_384_dataset_stats.json'
SOURCE = ROOT.parent/'action_residual_acs_20261019_v1/source/src/fastwam'
NORMALIZER = SOURCE/'datasets/lerobot/utils/normalizer.py'
ROBOTWIN = ROOT.parent/'next_wam_20261022_v1/fastwam_source/third_party/RoboTwin'
DEPLOY = ROOT.parent/'low97_rescue_20261112_v2/robotwin_root/policy/fastwam_policy/deploy_policy.py'
DATA_CONFIG = ROOT.parent/'next_wam_20261022_v1/fastwam_source/configs/data/robotwin.yaml'
JOINTS = list(range(6))+list(range(7,13))
GRIPPERS = [6,13]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value,dtype=np.float32).tobytes()).hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def native_normalizer():
    # Extract the original standalone class, avoiding package/model initialization.
    tree=ast.parse(NORMALIZER.read_text())
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='SingleFieldLinearNormalizer')
    namespace={'torch':torch,'NormMode':str}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(NORMALIZER),'exec'),namespace)
    data=read(STATS)['action']['default']
    stats={k.removeprefix('global_'):torch.tensor(v,dtype=torch.float32)
           for k,v in data.items() if k.startswith('global_')}
    normalizer=namespace['SingleFieldLinearNormalizer'](stats,mode='z-score')
    assert normalizer.scale.shape==(14,) and torch.isfinite(normalizer.scale).all()
    return normalizer


def metric(low,high):
    low,high=np.asarray(low,dtype=np.float64),np.asarray(high,dtype=np.float64)
    delta=high-low
    denominator=float(np.linalg.norm(low))
    return dict(rmse=float(np.sqrt(np.mean(delta**2))),mae=float(np.mean(np.abs(delta))),
                max_absolute=float(np.max(np.abs(delta))),
                p95_absolute=float(np.quantile(np.abs(delta),.95)),
                relative_l2_to_low= float(np.linalg.norm(delta)/denominator) if denominator>0 else None,
                low_rms=float(np.sqrt(np.mean(low**2))),
                differing_coordinates=int(np.count_nonzero(delta)),coordinates=int(delta.size))


def load_source(case,arm,pins):
    source=case[arm]
    episode_path=Path(source['episode_path']);input_path=Path(source['input_path'])
    for path,expected in [(episode_path,source['episode_sha256']),(input_path,source['input_sha256'])]:
        if sha(path)!=expected:raise ValueError(('Source file changed',str(path)))
        pins[str(path)]=expected
    episode=read(episode_path)
    assert (episode['H'],episode['N'],episode['replan_steps'])==(32,10,8)
    assert episode['task']==case['task'] and episode['scene_seed']==case['scene_seed']
    assert episode['success']==source['success']==case[arm+'_success']
    plan=episode['plans'][case['index']]
    assert plan['planning_index']==case['index'] and plan['budget']==source['budget']
    with np.load(input_path,allow_pickle=False) as data:
        action=np.asarray(data['action'],dtype=np.float32)
        assert action.shape==(32,14) and np.isfinite(action).all()
        payload=hashlib.sha256(data['input_image'].tobytes()+data['proprio'].tobytes()+str(data['prompt'].item()).encode()).hexdigest()
        assert payload==plan['input_sha256']==source['input_payload_sha256']
    assert array_sha(action)==source['action_sha256']==plan['action_sha256']
    assert np.array_equal(action,np.asarray(source['action'],dtype=np.float32))
    assert np.array_equal(action,np.asarray(plan['action'],dtype=np.float32))
    config_path=episode_path.parent.parent/'config.json';config=read(config_path)
    assert config['dataset_stats_path']==str(STATS) and config['mixed_precision']=='bf16'
    assert config['sim_task']=='robotwin_uncond_3cam_384_release_1e-4'
    pins[str(config_path)]=sha(config_path)
    return action,episode,plan


def windows(low,high,low_raw,high_raw):
    result={}
    for name,start,end in [('executed8',0,8),('full32',0,32),('first4',0,4),('next4',4,8)]:
        a,b=low_raw[start:end],high_raw[start:end]
        joint=metric(a[:,JOINTS],b[:,JOINTS])
        joint.update(rmse_deg=joint['rmse']*180/np.pi,max_absolute_deg=joint['max_absolute']*180/np.pi)
        left,right=metric(a[:,:6],b[:,:6]),metric(a[:,7:13],b[:,7:13])
        for m in (left,right):
            m.update(rmse_deg=m['rmse']*180/np.pi,max_absolute_deg=m['max_absolute']*180/np.pi)
        g0,g1=a[:,GRIPPERS],b[:,GRIPPERS]
        g0clip,g1clip=np.clip(g0,0,1),np.clip(g1,0,1)
        result[name]=dict(normalized_all14=metric(low[start:end],high[start:end]),
            joint12_rad=joint,left_joint6_rad=left,right_joint6_rad=right,
            gripper2_unclipped_command=metric(g0,g1),gripper2_clipped_target=metric(g0clip,g1clip),
            left_gripper_clipped_target=metric(g0clip[:,0],g1clip[:,0]),
            right_gripper_clipped_target=metric(g0clip[:,1],g1clip[:,1]),
            gripper_clipping_counts=dict(low=int(((g0<0)|(g0>1)).sum()),high=int(((g1<0)|(g1>1)).sum())),
            action_steps=end-start)
    return result


def flat_record(row):
    a,b=row['metrics']['executed8'],row['metrics']['full32']
    return dict(state_id=row['state_id'],task=row['task'],scene=row['scene'],plan_index0=row['plan_index0'],
        plan_number1=row['plan_number1'],outcome=row['outcome'],prefix_contains165=row['prefix_contains165'],
        normalized_rmse8=a['normalized_all14']['rmse'],normalized_mae8=a['normalized_all14']['mae'],
        normalized_maxabs8=a['normalized_all14']['max_absolute'],normalized_relative_l2_to97_8=a['normalized_all14']['relative_l2_to_low'],
        normalized_rmse32=b['normalized_all14']['rmse'],joint_rmse8_deg=a['joint12_rad']['rmse_deg'],
        joint_maxabs8_deg=a['joint12_rad']['max_absolute_deg'],left_joint_rmse8_deg=a['left_joint6_rad']['rmse_deg'],
        right_joint_rmse8_deg=a['right_joint6_rad']['rmse_deg'],
        gripper_rmse8_raw=a['gripper2_unclipped_command']['rmse'],
        gripper_maxabs8_raw=a['gripper2_unclipped_command']['max_absolute'],
        gripper_rmse8_clipped=a['gripper2_clipped_target']['rmse'],
        gripper_maxabs8_clipped=a['gripper2_clipped_target']['max_absolute'],
        joint_rmse32_deg=b['joint12_rad']['rmse_deg'])


def main():
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True)
    document=read(CASES);normalizer=native_normalizer()
    config=DATA_CONFIG.read_text()
    assert 'use_stepwise_action_norm: False' in config and 'norm_default_mode: "z-score"' in config
    assert 'action_state_transforms: null' in config
    pins={str(p.resolve()):sha(p) for p in [CASES,STATS,NORMALIZER,DATA_CONFIG,DEPLOY,
        ROBOTWIN/'envs/_base_task.py',ROBOTWIN/'envs/robot/robot.py',Path(__file__)]}
    rows=[]
    for case in document['rows']:
        low,low_episode,low_plan=load_source(case,'low',pins)
        high,high_episode,high_plan=load_source(case,'high',pins)
        assert low_plan['input_sha256']==high_plan['input_sha256']
        assert (low_plan['budget'],high_plan['budget'])==(97,165)
        for p0,p1 in zip(low_episode['plans'][:case['index']],high_episode['plans'][:case['index']]):
            assert (p0['budget'],p0['input_sha256'],p0['action_sha256'])==(p1['budget'],p1['input_sha256'],p1['action_sha256'])
        low_raw=normalizer.backward(torch.from_numpy(low)).numpy()
        high_raw=normalizer.backward(torch.from_numpy(high)).numpy()
        assert low_raw.dtype==high_raw.dtype==np.float32
        assert np.isfinite(low_raw).all() and np.isfinite(high_raw).all()
        rows.append(dict(state_id=case['state_id'],task=case['task'],scene=case['scene'],
            plan_index0=case['index'],plan_number1=case['index']+1,outcome=case['outcome'],
            low_success=case['low_success'],high_success=case['high_success'],
            prefix_contains165=case['prefix_has_high'],prefix_budget_sequence=case['prefix_budget_sequence'],
            low_action_sha256=array_sha(low),high_action_sha256=array_sha(high),
            low_denormalized_sha256=array_sha(low_raw),high_denormalized_sha256=array_sha(high_raw),
            source_episode_low=case['low']['episode_path'],source_episode_high=case['high']['episode_path'],
            metrics=windows(low,high,low_raw,high_raw),
            per_action_step_normalized_rmse=np.sqrt(np.mean((high.astype(float)-low.astype(float))**2,axis=1)).tolist()))
    assert len(rows)==42 and sum(r['outcome']=='rescue' for r in rows)==7
    summaries={}
    for outcome in ['rescue','harm','both_fail','both_succeed']:
        group=[flat_record(r) for r in rows if r['outcome']==outcome]
        summaries[outcome]=dict(states=len(group),**{name:dict(median=float(np.median([r[name] for r in group])),
            minimum=min(r[name] for r in group),maximum=max(r[name] for r in group))
            for name in ['normalized_rmse8','joint_rmse8_deg','joint_maxabs8_deg','gripper_maxabs8_clipped']})
    result=dict(scope='Recorded actual source candidate differences on42 repeatedly used development states; no WAM inference and no GT labels',
        paired_states=len(rows),rescues=7,first_plan_rescues=5,source_files=pins,
        normalization=dict(mode='global per-coordinate z-score',std_reg=1e-8,
            implementation='Native SingleFieldLinearNormalizer class executed alone onCPU; source float32 stats and native backward(x-offset)/scale',
            dtype='torch.float32 before metric accumulation in numpy.float64',stats_sha256=sha(STATS)),
        metric_definitions=dict(normalized_rmse='sqrt(mean((a165-a97)^2)) over selected action timesteps and14 global-standardized coordinates',
            relative_l2_to_low='||a165-a97||2 / ||a97||2 in the stated coordinate subset; vector-magnitude ratio, not percent action error or quality',
            joint_units='12 absolute joint-position targets in radians; converted to degrees for readability; no angular wrapping',
            gripper_units='Two normalized opening command coordinates;0..1 endpoints correspond to closed/open commands, not meters or observed finger positions',
            clipped_gripper='Nominal target clipped to[0,1], not actual physical trajectory; native TOPP interpolation and set_gripper rate limiting still apply',
            executed8='First8 candidate action targets, source execution prefix; full32 includes24 unexecuted planned actions'),
        limits=['Same-state action difference is not distance to a ground-truth action',
                'Statistics are retrospectively selected and cannot establish magnitude as an online budget signal',
                'Handover rescue atplan1 is conditioned on prior165; standaloneplan1 from all97 was not tested',
                'Joint/nominalgripper command differences do not specify endpoint displacement or actual contact outcome'],
        by_outcome=summaries,rows=rows)
    write(ROOT/'ACTION_DIFFERENCES.json',result)
    with (ROOT/'ACTION_DIFFERENCES.csv').open('w',newline='') as stream:
        flat=[flat_record(row) for row in rows]
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    report=['# 救回候选165与来源97动作的差异','',
        '使用同一当前输入的实际来源候选，不重新推理。全部42对逐项验证NPZ、episode、动作哈希和共同前缀；其中7对为旧最终结果不同的救回状态，5对位于首次plan。', '',
        '主口径为实际执行的前8步。归一化RMSE按14维全局z-score坐标计算；物理口径仅对12个关节位置目标计算RMS与最大差，单位为度。夹爪单列，不能与关节角混算。完整32步包含24个未执行计划动作，仅作诊断。', '',
        '|任务/scene|第几次plan|前8归一化RMSE|完整32归一化RMSE|前8关节RMS差°|前8关节最大差°|前8夹爪最大目标差，百分点|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['outcome']!='rescue':continue
        r=flat_record(row)
        report.append(f"|{r['task']} / {r['scene']}|{r['plan_number1']}|{r['normalized_rmse8']:.6f}|{r['normalized_rmse32']:.6f}|{r['joint_rmse8_deg']:.4f}|{r['joint_maxabs8_deg']:.4f}|{100*r['gripper_maxabs8_clipped']:.4f}|")
    report += ['', 'handover的第2次plan以第1次已使用165为共同前缀；它不是纯97前缀上单独升级第2次成功。夹爪百分点表示0–1名义开合目标的百分比刻度，经过clip但未计入控制器逐物理步的插值/限速，不等于实际指尖位移。', '',
        '|旧来源结局类别|对数|前8归一化RMSE中位数|前8关节RMS差°中位数|',
        '|---|---:|---:|---:|']
    for outcome,summary in summaries.items():
        report.append(f"|{outcome}|{summary['states']}|{summary['normalized_rmse8']['median']:.6f}|{summary['joint_rmse8_deg']['median']:.4f}|")
    report += ['', '这些差值只回答两种计算预算输出相差多少，不能直接判定哪一个更正确。165成功也不等于165是GT；本文件没有专家GT或完整计算教师的误差数值。', '',
        '绝对关节目标未做角度wrap，遵循原生qpos控制语义。每个动作步、左右手、夹爪原始/clip目标、前4/后4及相对向量范数指标见ACTION_DIFFERENCES.json。相对范数的分母为对应97动作向量范数，不能解释为任务误差百分比。', '',
        '反归一化复用原SingleFieldLinearNormalizer类的CPU float32计算，保留std_reg=1e−8和真实统计文件。没有把proprio的归一化值直接减到动作上。所有输入来源哈希与脚本哈希均写入JSON。']
    (ROOT/'METRICS_ZH.md').write_text('\n'.join(report)+'\n')
    for row in rows:
        if row['outcome']=='rescue':print(json.dumps(flat_record(row),ensure_ascii=False))
    print('ACTION_DIFFERENCES_COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    main()
