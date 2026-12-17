"""Report every frozen scene/controller, including failures and missing runs."""
import csv
import statistics
from common import ROOT, cases, protocol, load_episode, write, sha


def longest_high(plans):
    maximum = current = 0
    for plan in plans[1:]:
        current = current + 1 if plan['budget'] == 165 else 0
        maximum = max(maximum, current)
    return maximum


def summarize(records):
    if not records: return dict(completed=0, successes=0, sr=None)
    plans = [p for r in records for p in r['plans']]
    history = [p for r in records for p in r['plans'][1:]]
    times = [p['wall_ms'] for p in plans if 'wall_ms' in p]
    return dict(completed=len(records), successes=sum(r['success'] for r in records),
        sr=sum(r['success'] for r in records)/len(records),
        plans=len(plans), high_plans=sum(p['budget']==165 for p in plans),
        history_plans=len(history), history_high_plans=sum(p['budget']==165 for p in history),
        history_high_fraction=sum(p['budget']==165 for p in history)/len(history) if history else None,
        total_layer_calls=sum(p['layer_calls'] for p in plans),
        mean_layer_calls=sum(p['layer_calls'] for p in plans)/len(plans),
        inference_ms_count=len(times), mean_inference_ms=statistics.mean(times) if times else None,
        median_inference_ms=statistics.median(times) if times else None,
        total_inference_ms=sum(times) if times else None,
        total_rollout_wall_s=sum(r['rollout_wall_s'] for r in records))


def analyze():
    p = protocol(); records = []; pending = []
    for task in p['tasks']:
        for c in cases(task):
            row = load_episode(task, 'search', c['case_id'])
            if row is None: pending.append(c)
            else: records.append(row)
    arms = {a: summarize([r for r in records if r['controller']==a]) for a in p['arms']}
    scenes = []
    for task in p['tasks']:
        for scene in p['scene_ids']:
            rr = {r['controller']:r for r in records if r['task']==task and r['case']['scene_id']==scene}
            if len(rr) == len(p['arms']):
                assert len({r['plans'][0]['input_sha256'] for r in rr.values()}) == 1, (task, scene, 'First-plan inputs differ')
                assert len({r['plans'][0]['action_sha256'] for a,r in rr.items() if a != 'fixed97'}) == 1, (task, scene, 'First165 actions differ')
            scenes.append(dict(task=task, scene_id=scene, complete=len(rr)==len(p['arms']),
                arms={a:dict(success=r['success'], replans=r['replans'],
                    high_plans=sum(v['budget']==165 for v in r['plans']),
                    history_high_plans=sum(v['budget']==165 for v in r['plans'][1:]),
                    longest_history_high_streak=longest_high(r['plans']),
                    layer_calls=sum(v['layer_calls'] for v in r['plans']),
                    mean_layer_calls=statistics.mean(v['layer_calls'] for v in r['plans']),
                    rollout_wall_s=r['rollout_wall_s'], episode_id=r['episode_id']) for a,r in rr.items()}))
    paired = {}
    for baseline in ('fixed97','cold97','fixed165','random'):
        both = [s for s in scenes if 'cluster' in s['arms'] and baseline in s['arms']]
        wins = sum(s['arms']['cluster']['success'] and not s['arms'][baseline]['success'] for s in both)
        losses = sum(not s['arms']['cluster']['success'] and s['arms'][baseline]['success'] for s in both)
        paired[baseline] = dict(paired_scenes=len(both), cluster_wins=wins, cluster_losses=losses,
            sr_delta=(wins-losses)/len(both) if both else None)
    result = dict(completed_rollouts=len(records), pending_cases=len(pending), expected_rollouts=sum(len(cases(t)) for t in p['tasks']),
        complete_scenes=sum(s['complete'] for s in scenes), scenes=scenes, arms=arms, paired_cluster=paired,
        pending=pending, manifest_sha256=sha(ROOT/'MANIFEST.json'),
        limitations=['Six new scenes are a small within-seen-task pilot.',
            'A plan upgraded inside an unsuccessful rollout is not automatically a harmful or useless individual intervention.',
            'Random and cluster have training-target matched upgrade frequency, not necessarily equal realized closed-loop cost.',
            'Timing includes live selector overhead if recorded in wall_ms; model loading/warmup/simulator are separate.',
            'Missing infrastructure cases remain missing, not policy failures.'])
    write(ROOT/'results/RESULTS.json', result)
    table = []
    for r in records:
        v = summarize([r]); table.append(dict(task=r['task'],scene_id=r['case']['scene_id'],
            case_id=r['episode_id'],controller=r['controller'],success=int(r['success']),
            replans=r['replans'],high_plans=v['high_plans'],history_high_plans=v['history_high_plans'],
            mean_layer_calls=v['mean_layer_calls'],mean_inference_ms=v['mean_inference_ms'],
            rollout_wall_s=r['rollout_wall_s'],longest_history_high_streak=longest_high(r['plans'])))
    if table:
        with (ROOT/'results/EPISODES.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    lines = ['# 冻结聚类门：新场景闭环验证','',
        f"已完成 {len(records)}/{result['expected_rollouts']} 条 rollout，{result['complete_scenes']}/6 个场景的全部对照齐全。未完成不计失败。",'',
        '聚类模型和阈值冻结后，两个任务按新 seed 顺序各准入三个专家可执行场景；全部场景在策略运行前冻结。',
        'fixed97 全程低预算；cold97 首 plan165、之后97；fixed165 全程165；random 与 cluster 首 plan165、之后各自选97/165。cold97用于隔离首plan高预算作用。','',
        '|方法|完成|成功|SR|平均action block/plan|历史plan高预算数|平均推理ms|','|---|---:|---:|---:|---:|---:|---:|']
    for a,v in arms.items():
        if not v['completed']: lines.append(f'|{a}|0|0|—|—|—|—|'); continue
        ms='—' if v['mean_inference_ms'] is None else f"{v['mean_inference_ms']:.2f}"
        lines.append(f"|{a}|{v['completed']}|{v['successes']}|{v['sr']:.1%}|{v['mean_layer_calls']:.2f}|{v['history_high_plans']}/{v['history_plans']}|{ms}|")
    lines += ['', '|任务/场景|fixed97|cold97|fixed165|random|cluster|','|---|---|---|---|---|---|']
    for s in scenes:
        cells=[]
        for a in ('fixed97','cold97','fixed165','random','cluster'):
            v=s['arms'].get(a); cells.append('—' if v is None else f"{int(v['success'])}；高{v['high_plans']}/{v['replans']}")
        lines.append(f"|{s['task']}/{s['scene_id']}|"+'|'.join(cells)+'|')
    lines += ['', '只有全部相关对照完成的场景进入对应配对比较；不同长度轨迹的总计算量和每次推理均值均保留，不能只比较成功轨迹。',
        '本轮记录高预算比例和连续高预算长度以检查选择是否过粗；没有逐 plan 的因果干预标签，因此不把每个无变化或失败 rollout 中的升级直接称为无效或有害。',
        '六个场景只构成小规模新场景试验，不能证明任务外泛化或统计等效。详细记录见 RESULTS.json 与 EPISODES.csv。','']
    (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines))
    return result


if __name__=='__main__': analyze()
