"""Cross-task rescue catalog, keeping previously exposed scenes and doses explicit."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
AUDITS=ROOT.parent
sys.path.insert(0,str(AUDITS/'rescue_trigger_discovery_20261119_v1'))
from build_pairs import collect_pairs, SOURCE_NAMES


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main():
    names=list(SOURCE_NAMES)+['rescue_timing_contrast_20261119_v1']
    pairs,audit=collect_pairs([AUDITS/n for n in names])
    by_scene=defaultdict(list)
    for row in pairs:
        by_scene[row['scene_key']].append(row)
    rescues=[]
    rank={name:i for i,name in enumerate(names)}
    for key,windows in by_scene.items():
        positives=[r for r in windows if r['label']==1]
        if not positives:
            continue
        # Keep the first historical successful experiment; no outcome-dependent
        # choice of a cleaner-looking phase or larger/smaller action difference.
        representative=min(positives,key=lambda r:(rank[r['source_root']],int(Path(r['intervention_path']).stem)))
        low=read(representative['control_path']); high=read(representative['intervention_path'])
        initial_equal=low['plans'][0]['input_sha256']==high['plans'][0]['input_sha256']
        assert initial_equal and low['success'] is False and high['success'] is True
        first=representative['plan_index0']
        assert all(p['budget']==97 for p in low['plans'])
        assert low['plans'][first]['input_sha256']==high['plans'][first]['input_sha256']
        first_action=next((i+1 for i,(a,b) in enumerate(zip(low['plans'],high['plans']))
                           if a['action_sha256']!=b['action_sha256']),None)
        first_input=next((i+1 for i,(a,b) in enumerate(zip(low['plans'],high['plans']))
                          if a['input_sha256']!=b['input_sha256']),None)
        high_count=sum(p['budget']==165 for p in high['plans'])
        calls=sum(p['layer_calls'] for p in high['plans'])
        assert calls==len(high['plans'])*97+high_count*68
        rescues.append(dict(task=low['task'],scene_key=key,scene_seed=low['scene_seed'],
            source_root=representative['source_root'],canonical_scene_id=low['canonical_scene_id'],
            representative=representative,
            successful_windows_plan_numbers1=[list(i+1 for i in r['high_indices0']) for r in positives],
            tested_interventions=[dict(source_root=r['source_root'],high_plan_numbers1=[i+1 for i in r['high_indices0']],
                label=r['label'],episode=r['intervention_path']) for r in windows],
            group='first_plan_only' if representative['high_indices0']==[0] else
                  'first_two_plans' if representative['high_indices0']==[0,1] else 'later_plan',
            baseline_steps=low['steps'],baseline_plans=low['replans'],baseline_success=False,
            upgraded_steps=high['steps'],upgraded_plans=high['replans'],upgraded_success=True,
            high_plan_count=high_count,total_calls=calls,mean_calls_per_plan=calls/len(high['plans']),
            first_different_action_plan1=first_action,first_different_model_input_plan1=first_input,
            same_input_at_first_upgrade=True,physics_at_upgrade=representative['has_physics'],
            videos={'baseline':dict(path=low['video_path'],sha256=low['video_sha256']),
                    'upgrade':dict(path=high['video_path'],sha256=high['video_sha256'])}))
    rescues.sort(key=lambda r:(r['task'],r['source_root'],r['canonical_scene_id']))
    for i,row in enumerate(rescues,1):row['rescue_id']=f'R{i:02d}'
    assert len(rescues)==11 and len({r['task'] for r in rescues})==7
    summary=dict(rescued_scenes=len(rescues),tasks=len({r['task'] for r in rescues}),
        first_plan_only_scenes=sum(r['group']=='first_plan_only' for r in rescues),
        first_two_plan_scenes=sum(r['group']=='first_two_plans' for r in rescues),
        later_plan_scenes=sum(r['group']=='later_plan' for r in rescues),
        representative_rule='First historical source batch, then earliest successful episode ID; not chosen by visual explanation',
        interpretation='All selected from previously known rescue outcomes; mechanism discovery, not a prospective selector evaluation',
        provenance={'pair_builder':sha(AUDITS/'rescue_trigger_discovery_20261119_v1/build_pairs.py'),
                    'catalog_builder':sha(__file__)})
    write(ROOT/'CATALOG.json',dict(summary=summary,rescues=rescues,source_audit=audit))
    write(ROOT/'ALL_INTERVENTIONS.json',pairs)
    lines=['# 全部救回案例目录','',
        '7类任务、11个独立初始场景。场景ID只在源批次内有效；列出的窗口分别执行，不能组合解释。', '',
        '|编号|任务|来源批次/scene|代表升级plan|固定97步数|升级后步数|165次数/总plan|平均层调用|',
        '|---|---|---|---|---:|---:|---:|---:|']
    for r in rescues:
        window=','.join(str(i+1) for i in r['representative']['high_indices0'])
        lines.append(f"|{r['rescue_id']}|{r['task']}|{r['source_root']}/{r['canonical_scene_id']}|{window}|{r['baseline_steps']}|{r['upgraded_steps']}|{r['high_plan_count']}/{r['upgraded_plans']}|{r['mean_calls_per_plan']:.2f}|")
    lines+=['','首次不同动作是预算干预的直接输出差，不等于首次任务事件差异。不同模型输入可来自proprio命令差，不能直接解释为可见物理差异。',
            '平均层调用只描述成功混合轨迹的动作计算；不是完整模型或rollout加速比。详细视频、全部窗口、输入和来源哈希见CATALOG.json。']
    (ROOT/'CATALOG_ZH.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
