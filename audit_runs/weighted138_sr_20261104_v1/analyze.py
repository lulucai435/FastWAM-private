"""Paired developmental SR screen with immutable audited historical controls."""
from __future__ import annotations

import argparse
import csv
import fcntl
import importlib.util
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'cache_repair_rollout_20261030_v2'
SPEC = importlib.util.spec_from_file_location('_weighted138_sr_stats',OLD/'analyze.py')
STATS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STATS)
CANDIDATE = 'qfixed_weighted_b138_cg'
COMPARATORS = ('exchange1_cg','global50_cg')
METHODS = (CANDIDATE,*COMPARATORS)


def gather(common,tasks,n):
    rows={m:[] for m in METHODS}
    missing=[]
    pins={}
    for method in METHODS:
        for task in tasks:
            for index in range(n):
                row=common.load_episode(task,method,index)
                if row is None:
                    missing.append(dict(method=method,task=task,episode_id=index))
                else:
                    assert (row['task'],row['method'],row['episode_id'])==(task,method,index)
                    assert len(row['plans'])==row['replans']>0
                    rows[method].append(row)
                    path=common.episode_path(task,method,index)
                    pins[str(path)]=common.sha(path)
    return rows,missing,pins


def build_result(rows,tasks,n,scope,missing,formal_scope):
    methods={m:STATS.method_summary(rows[m],tasks,n) for m in METHODS}
    complete=all(v['complete'] for v in methods.values())
    comparisons=[STATS.paired_comparison(CANDIDATE,m,rows,tasks,n) for m in COMPARATORS]
    return dict(scope=scope,formal_scope=formal_scope,complete=complete,
        formal_result=bool(formal_scope and complete),tasks=tasks,episodes_per_task_method=n,
        expected_new_rollouts=len(tasks)*n,completed_new_rollouts=len(rows[CANDIDATE]),
        expected_control_records=2*len(tasks)*n,
        completed_control_records=sum(len(rows[m]) for m in COMPARATORS),
        candidate=CANDIDATE,comparators=list(COMPARATORS),methods=methods,
        comparisons=comparisons,missing=missing,closed_loop_sr=True,
        exploratory_screen=True,reused_seen_tasks_and_scenes=True,
        pairing='Same pinned canonical scene, instruction, seed and initial observation/actors; all available paired records checked by frozen loader.',
        timing_limitations=STATS.TIMING_LIMITATION,
        interpretation='Complete120-scene developmental SR screen' if formal_scope and complete else
            'Explicit partial subset/progress only; not the final120-scene result. Missing episodes are never failures.',
        limitations=['Previously evaluated12 tasks andcanonical scenes; not a fresh blind or unseen-task test.',
            'Frozen static138-call candidate selected from earlier offline screens; this is not a dynamic-budget rollout.',
            'Ten episodes per task provide limited power. Paired confidence intervals do not establish noninferiority without a prespecified margin.',
            'Historical controls ran in different GPU allocations and follow different trajectories; timing is descriptive, not a controlled same-GPU speedup.'])


def fmt(value,percent=False):
    if value is None:
        return '—'
    return f'{100*value:.2f}%' if percent else f'{value:.2f}'


def markdown(result):
    status='完整探索性 SR 结果' if result['formal_result'] else '部分结果；不是最终120场景结果'
    lines=['# weighted138 配对闭环 SR 筛查','',f'**状态：{status}。**','',
        f"范围 `{result['scope']}`；新策略完成 {result['completed_new_rollouts']}/{result['expected_new_rollouts']}，"
        f"历史对照核验 {result['completed_control_records']}/{result['expected_control_records']}。",'',
        '- 固定候选 `qfixed_weighted_b138_cg` 每次规划执行138次动作层；主对照 exchange1 同为138次，次对照 global50 为165次。',
        '- 每任务按 canonical scene seed 顺序取前10个，已核验为 episode 0–9；不依据成功或失败选场景。',
        '- 复用既有 seen 任务和场景；属于探索性配对SR筛查，不是新任务泛化或新盲测。',
        '- 相同初始场景、指令、噪声和原生成功判据；后续轨迹由各自策略执行。缺失不计作失败，也不替换场景。',
        '- 历史对照来自不同GPU分配，规划时延仅作描述，不能据此宣称同机加速比。','',
        '| 方法 | 完成/计划 | 成功数 | 完整范围宏SR | 已完成样本SR | 规划均值ms | 规划P95ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method in METHODS:
        row=result['methods'][method]
        lines.append(f"| {method} | {row['episodes']}/{row['expected_episodes']} | {row['successes']} | "
            f"{fmt(row['macro_sr'],True)} | {fmt(row['observed_pooled_sr'],True)} | "
            f"{fmt(row['planning_wall_ms']['mean'])} | {fmt(row['planning_wall_ms']['p95'])} |")
    lines += ['','范围不完整时宏SR留空；分片范围即使完整，也不能代替全12任务结果。','',
        '| 对照 | 配对数 | SR差（百分点） | 95%区间（百分点） | 仅候选成功 | 仅对照成功 |',
        '|---|---:|---:|---|---:|---:|']
    for row in result['comparisons']:
        ci=row['uncertainty']
        delta=f"{100*ci['macro_sr_delta']:+.2f}" if ci else '—'
        interval=f"[{100*ci['ci95'][0]:+.2f}, {100*ci['ci95'][1]:+.2f}]" if ci else '—'
        lines.append(f"| {row['comparator']} | {row['paired_episodes']}/{row['expected_paired_episodes']} | "
            f"{delta} | {interval} | {row['candidate_only_success']} | {row['comparator_only_success']} |")
    lines += ['','差值为候选减对照；按任务、再按任务内配对episode重采样。缺失时仅描述明确共同完成的子集。',
        '小样本区间与未显著差异不能自动证明无损或非劣效。','',
        '| 任务 | weighted138 | exchange1 | global50 |','|---|---:|---:|---:|']
    for task in result['tasks']:
        cells=[]
        for method in METHODS:
            row=next(r for r in result['methods'][method]['per_task'] if r['task']==task)
            cells.append(f"{row['successes']}/{row['episodes']} ({fmt(row['sr'],True)})")
        lines.append('| '+task+' | '+' | '.join(cells)+' |')
    lines += ['','| 方法 | 实际层调用分布 | rollout总秒 | 预热总秒 |','|---|---|---:|---:|']
    for method in METHODS:
        row=result['methods'][method]
        lines.append(f"| {method} | `{json.dumps(row['layer_calls_histogram'],sort_keys=True)}` | "
            f"{row['rollout_wall_s']['total']:.1f} | {row['warmup_ms']['total']/1000:.1f} |")
    lines += ['','离线RMSE收益是否转化为闭环收益，以本表的真实配对成功结果判断。本轮仅验证冻结静态调度。','',
        '- [数值与缺失清单](RESULTS.json)','- [逐episode记录](EPISODES.csv)',
        '- [来源与哈希](PROVENANCE.json)','']
    return '\n'.join(lines)


def csv_text(rows):
    stream=io.StringIO(newline='')
    writer=csv.writer(stream)
    writer.writerow(['task','method','episode_id','scene_seed','success','steps','replans',
        'rollout_wall_s','mean_planning_wall_ms','warmup_ms','pair_sha256','video_sha256'])
    for method in METHODS:
        for row in rows[method]:
            writer.writerow([row['task'],method,row['episode_id'],row['scene_seed'],int(row['success']),
                row['steps'],row['replans'],row['rollout_wall_s'],
                sum(p['wall_ms'] for p in row['plans'])/len(row['plans']),
                sum(p['warmup_ms'] for p in row['plans']),row['pair_sha256'],row['video_sha256']])
    return stream.getvalue()


def atomic_text(path,text):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def publish(common,out,result,rows,episode_files):
    out.mkdir(parents=True,exist_ok=True)
    complete_path=out/'COMPLETE.json'
    if complete_path.exists():
        assert result['formal_result'], 'A partial result cannot overwrite a formal result'
        complete=common.read(complete_path)
        for name,digest in complete['files'].items():
            assert common.sha(out/name)==digest, name
        assert common.read(out/'PROVENANCE.json')['episode_files']==episode_files
        return 'existing_complete_verified'
    provenance=dict(episode_files=episode_files,manifest_sha256=common.sha(common.ROOT/'MANIFEST.json'),
        baseline_reuse_audit_sha256=common.sha(common.ROOT/'BASELINE_REUSE_AUDIT.json'),
        statistics_source=str(OLD/'analyze.py'),statistics_sha256=common.sha(OLD/'analyze.py'),
        missing=result['missing'],timing_limitations=result['timing_limitations'],
        selection='Fixed first10 canonical scene seeds per task; no outcome filtering')
    common.write(out/'RESULTS.json',result)
    atomic_text(out/'REPORT_ZH.md',markdown(result))
    atomic_text(out/'EPISODES.csv',csv_text(rows))
    common.write(out/'PROVENANCE.json',provenance)
    if result['formal_result']:
        files={name:common.sha(out/name) for name in ('RESULTS.json','REPORT_ZH.md','EPISODES.csv','PROVENANCE.json')}
        common.write(complete_path,dict(complete=True,new_rollouts=result['completed_new_rollouts'],
            reused_controls=result['completed_control_records'],manifest_sha256=provenance['manifest_sha256'],files=files))
        return 'formal_complete_published'
    return 'partial_published'


def run(common,shard=None,require_complete=False):
    protocol=common.read(common.ROOT/'PROTOCOL.json')
    n=protocol['episodes_per_task_method']
    assert protocol['methods']==[CANDIDATE] and n==10
    # One lock covers partial and final files so concurrent finishing shards
    # cannot observe a half-published report or overwrite completed artifacts.
    with (common.ROOT/'ANALYSIS.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if shard is not None:
            tasks=protocol['shard_tasks'][str(shard)]
            rows,missing,pins=gather(common,tasks,n)
            result=build_result(rows,tasks,n,f'shard{shard}',missing,False)
            publish(common,common.ROOT/'jobs'/str(shard)/'analysis',result,rows,pins)
        tasks=protocol['tasks']
        rows,missing,pins=gather(common,tasks,n)
        result=build_result(rows,tasks,n,'all12_tasks',missing,True)
        out=common.ROOT/'results'
        if not result['formal_result']:
            out=out/'partial'
        status=publish(common,out,result,rows,pins)
        print('SR_ANALYSIS',status,result['completed_new_rollouts'],result['completed_control_records'],flush=True)
        if require_complete and not result['formal_result']:
            raise RuntimeError('Final analysis requested before all120 new and240 control episodes completed')
        return result


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--shard',type=int,choices=range(3))
    mode.add_argument('--final',action='store_true',help='Require every prespecified rollout andcontrol; fail if incomplete')
    args=parser.parse_args()
    import run_common as common
    run(common,args.shard,args.final)


if __name__=='__main__':
    main()
