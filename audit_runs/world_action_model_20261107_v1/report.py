"""Aggregate complete fixed-state model screening; no statistical SR inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ('native_full','no_mask_full','worldcache2_terminal','worldcache4_terminal','global50','exchange138')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); tmp.replace(path)


def build(out):
    out = Path(out)
    cohort = read(ROOT/'COHORT.json')['states']
    assert len(cohort) == 8
    states, sources = [], {}
    for state in cohort:
        folder = out/'states'/f"state_{int(state['id']):05d}"
        receipt = read(folder/'COMPLETE.json')
        assert receipt['state_id'] == state['state_id']
        assert receipt['manifest_sha256'] == sha(ROOT/'MANIFEST.json')
        for name, digest in receipt['files'].items():
            assert sha(folder/name) == digest
            sources[str(folder/name)] = digest
        m = read(folder/'metrics.json')
        assert m['state'] == state and [r['arm'] for r in m['rows']] == list(ARMS)
        assert m['checks']['no_capture_during_timing'] and m['checks']['no_compile_during_timing']
        states.append(m)
    aggregate, flat = {}, []
    for arm in ARMS:
        rows = [next(r for r in s['rows'] if r['arm'] == arm) for s in states]
        aggregate[arm] = dict(n=8, rmse8_mean=float(np.mean([r['errors']['native_full']['rmse8'] for r in rows])),
            rmse32_mean=float(np.mean([r['errors']['native_full']['rmse32'] for r in rows])),
            rmse8_max_state=float(max(r['errors']['native_full']['rmse8'] for r in rows)),
            rmse8_vs_nomask_mean=float(np.mean([r['errors']['no_mask_full']['rmse8'] for r in rows])),
            rmse8_vs_fresh_split_mean=float(np.mean([r['errors']['fresh_split']['rmse8'] for r in rows])),
            floor_confounded_states=sum(r['numerical_floor_confounded'] for r in rows),
            actual_counts=rows[0]['actual_counts'],
            mean_state_median_ms={k:float(np.mean([r['timing'][k]['median'] for r in rows]))
                                  for k in ('action_event','action_wall','model_wall')},
            mean_state_p95_ms={k:float(np.mean([r['timing'][k]['p95'] for r in rows]))
                               for k in ('action_event','action_wall','model_wall')})
        for state, row in zip(states, rows):
            base = next(r for r in state['rows'] if r['arm'] == 'no_mask_full')
            flat.append(dict(state_id=state['state']['state_id'],task=state['state']['task_name'],arm=arm,
                rmse8=row['errors']['native_full']['rmse8'],rmse32=row['errors']['native_full']['rmse32'],
                rmse8_vs_nomask=row['errors']['no_mask_full']['rmse8'],
                rmse8_vs_fresh_split=row['errors']['fresh_split']['rmse8'],
                model_wall_ms=row['timing']['model_wall']['median'],
                action_wall_ms=row['timing']['action_wall']['median'],
                action_event_ms=row['timing']['action_event']['median'],
                model_wall_reduction_vs_nomask=1-row['timing']['model_wall']['median']/base['timing']['model_wall']['median'],
                floor_confounded=row['numerical_floor_confounded']))
    for arm, item in aggregate.items():
        base = aggregate['no_mask_full']['mean_state_median_ms']
        item['latency_reduction_vs_nomask'] = {k:1-v/base[k] for k,v in item['mean_state_median_ms'].items()}
    result = dict(status='complete', states=8, aggregate=aggregate, per_state=states, source_sha256=sources,
        sr_measured=False, development_only=True,
        error_scope='Normalized model actions, reference is same-state compiled+CG native full',
        timing_scope='Only action is compiled+CG; full-call wall includes native upstream and decoded CPU input staging/CPU output',
        timing_exclusions=['disk decode','simulator','model loading','compilation','warmup'],
        floor_gate_scope='Inherited RMSE32<=.02/maxabs<=.25 is a backend failure gate, not a quality or negligible-floor guarantee')
    dump(out/'RESULTS.json', result)
    with (out/'per_state.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines = ['# 世界读取分离：8个真实状态的模型筛查', '',
        '8个固定development状态，各来自一个任务。结果用于机制与速度筛查，不是新任务泛化或闭环SR。',
        '所有方法在同设备、同观察与噪声上运行；动作loop使用torch.compile + CUDA Graph，上游图像、文本和video prefill保持原生eager。',
        'no_mask_full仅移除混合action/world self-attention中的全True mask；文本/本体cross-attention的mask保留，不能把它称为全模型最强精确实现。',
        '完整调用wall包含已解码CPU输入的设备搬运、原生infer_action和CPU动作返回；不包含磁盘解码、仿真器、初始化或编译。', '',
        '| 方法 | 前8 RMSE均值 | 全32 RMSE均值 | action wall ms | 完整调用wall ms | 完整wall相对no-mask下降 |',
        '|---|---:|---:|---:|---:|---:|']
    for arm, a in aggregate.items():
        lines.append(f"| {arm} | {a['rmse8_mean']:.7f} | {a['rmse32_mean']:.7f} | "
                     f"{a['mean_state_median_ms']['action_wall']:.3f} | {a['mean_state_median_ms']['model_wall']:.3f} | "
                     f"{a['latency_reduction_vs_nomask']['model_wall']:.2%} |")
    lines += ['', '时延表为8个状态各自7轮中位数的均值，具体分布/P95/交错顺序见JSON与逐状态CSV。', '',
        '| 方法 | fresh整块 | joint attention | world分支 | action分支 | world缓存命中 |',
        '|---|---:|---:|---:|---:|---:|']
    for arm, a in aggregate.items():
        c=a['actual_counts'];lines.append(f"| {arm} | {c['block']} | {c['joint']} | {c['world']} | {c['action']} | {c['world_cache_hit']} |")
    lines += ['', '不同列是不同计算单位，不能把180次world读取与138次完整块调用直接当作同成本。world缓存仍保持所有投影、FFN与action分支fresh。', '',
        '数值门禁继承RMSE32≤0.02、maxabs≤0.25，用于拒绝实现/后端异常；通过并不意味着数值底噪可忽略。no-mask和fresh-split与native的每状态差异、world-cache相对这两者的误差均单列保存。',
        '若fresh-split的RMSE8底噪不小于world-cache相对fresh-split的误差，则标为numerical_floor_confounded，不能把误差变化全部归因于缓存。', '',
        '| 方法 | RMSE8 vs no-mask | RMSE8 vs fresh split | 数值底噪混杂状态数 |',
        '|---|---:|---:|---:|']
    for arm in ('worldcache2_terminal','worldcache4_terminal'):
        a=aggregate[arm];lines.append(f"| {arm} | {a['rmse8_vs_nomask_mean']:.7f} | {a['rmse8_vs_fresh_split_mean']:.7f} | {a['floor_confounded_states']}/8 |")
    lines += ['', '刷新2的步骤为[0,2,4,6,8,9]，刷新4为[0,4,8,9]；末步全部fresh，与前一微基准不同，不能直接移用其速度。',
        '下一步只在完整调用收益、动作误差及相对global50/exchange的权衡均值得继续时扩大；本轮不自动启动SR或重新选择预测器。', '']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines))
    dump(out/'COMPLETE.json',dict(completed=time.time(),states=8,manifest_sha256=sha(ROOT/'MANIFEST.json'),
        files={name:sha(out/name) for name in ('RESULTS.json','REPORT_ZH.md','per_state.csv')}))
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);build(p.parse_args().output)
