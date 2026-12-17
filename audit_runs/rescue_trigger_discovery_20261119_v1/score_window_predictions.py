"""Score pre-frozen predictions on newly completed timing interventions."""
import hashlib
from pathlib import Path

from evaluate import ROOT, read, write, describe_predictions


def main():
    target=ROOT.parent/'rescue_timing_contrast_20261119_v1'
    frozen_path=target/'FROZEN_PREDICTIONS.json'
    frozen=read(frozen_path)
    cases=read(target/'CASES.json')
    rows=[]
    for prediction in frozen['predictions']:
        task, case_id=prediction['task'], prediction['case_id']
        path=target/'runs'/task/'search'/'episodes'/f'{case_id:04d}.json'
        if not path.exists():
            continue
        episode=read(path)
        source=prediction['source_control']
        assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()==source['sha256']
        baseline=read(source['path'])
        index=prediction['plan_number1']-1
        assert episode['case']==cases['tasks'][task][case_id]
        high=[i for i,p in enumerate(episode['plans']) if p['budget']==165]
        reached=index<len(episode['plans'])
        assert high==([index] if reached else [])
        if reached:
            assert episode['plans'][index]['input_sha256']==prediction['input_sha256']
        rows.append(dict(pair_id=f'{task}/{case_id:04d}',scene_key=prediction['scene_key'],task=task,
            plan_number1=index+1,reached=reached,label=int(episode['success'])-int(baseline['success']),
            baseline_success=bool(baseline['success']),intervention_success=bool(episode['success']),
            source_episode=str(path),models=prediction['models']))
    names=sorted(frozen['predictions'][0]['models'])
    scores={name:describe_predictions(rows,[r['models'][name]['select'] for r in rows]) for name in names}
    result=dict(status='complete' if len(rows)==len(frozen['predictions']) else 'partial',
        completed=len(rows),expected=len(frozen['predictions']),
        frozen_predictions_sha256=hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        interpretation='New intervention windows on previously exposed scenes; fixed predictions exclude all target-scene old labels. Partial figures descriptive only; not a deployed rollout SR.',
        estimand='One165_at_selected_plan_then97 versus all97; each row a separate rollout',
        models=scores,rows=rows)
    output=target/'results';output.mkdir(exist_ok=True)
    write(output/'SIGNAL_PREDICTIONS.json',result)
    lines=['# 新窗口上的预冻结信号预测', '',f"完成 {len(rows)}/{len(frozen['predictions'])} 个新窗口。", '',
        '预测在新干预运行之前冻结，每个模型拟合时排除了目标场景全部旧标签。这里仍是已曝光初始场景上的新时刻测试，不能当成新场景泛化或动态策略SR。', '',
        '|信号|选中点|救回|伤害|独立救回/伤害场景|场景内匹配随机净收益期望|',
        '|---|---:|---:|---:|---:|---:|']
    for name,s in scores.items():
        lines.append(f"|{name}|{s['selected']}|{s['rescues']}|{s['harms']}|{s['rescued_scenes']}/{s['harmed_scenes']}|{s['scene_matched_count_random_expected_gain']:.3f}|")
    lines += ['', '未完成时各场景覆盖不齐，表中数字只作进度；全部完成后才比较。预测只负责评分，不筛掉任何预定窗口。']
    (output/'SIGNAL_PREDICTIONS_ZH.md').write_text('\n'.join(lines)+'\n')
    print(f'FROZEN_SIGNAL_SCORE {len(rows)}/{len(frozen["predictions"])}')


if __name__=='__main__':
    main()
