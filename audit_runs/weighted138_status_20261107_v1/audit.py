"""Read-only source audit; writes only this dated status snapshot directory."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / 'weighted138_sr_20261104_v1'
OPS = RUN / 'jobs/operations_20261105_v1'
sys.path.insert(0, str(RUN))
import run_common as common


def load(path):
    return json.loads(Path(path).read_text())


def main():
    spec = importlib.util.spec_from_file_location('weighted138_dated_status', RUN/'analyze.py')
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    protocol = load(RUN/'PROTOCOL.json')
    snapshot = load(ROOT/'OBSERVED_SCOPE.json')
    allowed = {tuple(pair) for pair in snapshot['candidate_completed_pairs']}
    for path, digest in snapshot['episode_files'].items():
        assert common.sha(path) == digest, path
    def observed_episode(task, method, index):
        if method == analysis.CANDIDATE and (task, index) not in allowed:
            return None
        return common.load_episode(task, method, index)
    observed_common = SimpleNamespace(load_episode=observed_episode,
        episode_path=common.episode_path, sha=common.sha)
    rows, missing, pins = analysis.gather(observed_common, protocol['tasks'], 10)
    result = analysis.build_result(rows, protocol['tasks'], 10,
        'all12_tasks_observed_20261107', missing, False)
    analysis.publish(common, ROOT/'partial', result, rows, pins)
    keys = {(r['task'], r['episode_id']) for r in rows[analysis.CANDIDATE]}
    matched = {method: [r for r in values if (r['task'], r['episode_id']) in keys]
               for method, values in rows.items()}
    full_tasks = [task for task in protocol['tasks']
                  if sum(r['task'] == task for r in rows[analysis.CANDIDATE]) == 10]
    full_rows = {method: [r for r in values if r['task'] in full_tasks]
                 for method, values in rows.items()}
    full_result = analysis.build_result(full_rows, full_tasks, 10,
        'nine_completed_tasks_only', [], False)
    analysis.publish(common, ROOT/'completed_tasks', full_result, full_rows,
        {k: v for k, v in pins.items() if any('/'+task+'/' in k for task in full_tasks)})

    source_pins = {str(p): common.sha(p) for p in
        [Path(__file__), ROOT/'OBSERVED_SCOPE.json', RUN/'analyze.py', RUN/'run_common.py', RUN/'PROTOCOL.json',
         RUN/'MANIFEST.json', OPS/'MONITOR.json']}
    attempts = []
    for directory in sorted((OPS/'shard1').glob('attempt*')):
        status = load(directory/'STATUS.json')
        platform = load(ROOT/'platform'/f"{status['job']}.json")
        telemetry = []
        for path in directory.glob('telemetry/*.jsonl'):
            telemetry += [json.loads(line) for line in path.read_text().splitlines()]
            source_pins[str(path)] = common.sha(path)
        groups = [c for row in telemetry for c in row.get('cgroup_memory', [])]
        max_events = {name: max((c.get('events', {}).get(name, 0) for c in groups), default=0)
                      for name in ('max', 'oom', 'oom_kill', 'oom_group_kill')}
        log = directory/'wrapper.log'
        classification = directory/'CONTINUATION_CLASSIFICATION.json'
        for path in (log, classification):
            source_pins[str(path)] = common.sha(path)
        row = dict(attempt=directory.name, job=status['job'], state=platform['state'],
            start_time=platform.get('start_time'), complete_time=platform.get('complete_time'),
            telemetry_records=len(telemetry), max_events=max_events,
            cgroup_peak_gib=max((c.get('current_bytes') or 0 for c in groups), default=0)/1024**3,
            last_sample_kind=telemetry[-1]['kind'] if telemetry else None,
            classification=load(classification),
            platform_reason_available=False,
            interpretation='Worker-wide abrupt termination consistent with preemption; API exposes no reason, so not independently confirmed platform cause.')
        attempts.append(row)
    for path in (ROOT/'platform').glob('*.json'):
        source_pins[str(path)] = common.sha(path)
    for path in (RUN/'runs/handover_block/qfixed_weighted_b138_cg').glob('worker_*.log'):
        source_pins[str(path)] = common.sha(path)
    summary = dict(completed_new=len(keys), expected_new=120,
        matched_methods={m: dict(successes=sum(r['success'] for r in values), episodes=len(values),
            sr=sum(r['success'] for r in values)/len(values)) for m, values in matched.items()},
        missing=missing, completed_tasks=full_tasks, failed_shard_attempts=attempts,
        live_platform_states={p.stem: load(p)['state'] for p in (ROOT/'platform').glob('*.json')},
        source_sha256=source_pins,
        scope='Dated observed subset, not final120 or new blind evaluation. Missing records never counted as failures.')
    common.write(ROOT/'SUMMARY.json', summary)
    text = ['# weighted138 SR：2026-11-07 状态核验', '',
        '已完成 **98/120** 个新 rollout；分片0与2各40个完成，分片1完成18/40。当前原作业均为终态，不能继续使用11月5日保存的 RUNNING 快照判断还在运行。', '',
        '平台只读核验：pt-zsxljg2t、pt-cj60vdz3 均 SUCCEEDED；分片1的 pt-naxb45zy、pt-u2uwplpv、pt-jpie1zbo 均 FAILED。控制器在11月5日15:22（北京时间）因分片1达到3次尝试上限而退出；分片2之后仍独立运行到16:43成功。', '',
        '分片1第三次尝试从 handover_block 的 episode2 续跑到完成 episode7，之后在 episode8 通过数值预热后发生整worker突断。三次记录均无OOM计数增长，原分类为 preemption-consistent；平台describe未提供终止reason，故不能把这种本地推断写成平台确认。', '',
        '| 分片1尝试 | job | 监控样本 | cgroup峰值GiB | OOM/max事件 |',
        '|---|---|---:|---:|---|']
    for row in attempts:
        text.append(f"| {row['attempt']} | {row['job']} | {row['telemetry_records']} | {row['cgroup_peak_gib']:.2f} | {json.dumps(row['max_events'])} |")
    text += ['', '剩余22个固定场景：handover_block 的8、9；open_microwave 的0–9；put_bottles_dustbin 的0–9。恢复时保留已完成98条，只归档未完成episode的计划日志和视频，不替换场景、不按结果筛选。', '',
        '## 相同已完成98个场景的对照', '',
        '以下仅比较完全相同的98个scene/episode；不能将历史完整120个的分母与当前98个混比。冻结loader已核验98个新记录和240个历史记录的场景、运行配置、门禁、视频及来源指纹。', '',
        '| 方法 | 每次规划动作层调用 | 成功/相同98场景 | SR |', '|---|---:|---:|---:|']
    for method, calls in ((analysis.CANDIDATE, 138), ('exchange1_cg', 138), ('global50_cg', 165)):
        s = summary['matched_methods'][method]
        text.append(f"| {method} | {calls} | {s['successes']}/{s['episodes']} | {s['sr']:.2%} |")
    text += ['', '目前weighted138与exchange138同为86/98，未显示闭环优势。相比global50少成功5个，计算量也较低；这是部分已完成样本，不能作为最终120场景结论。', '',
        '| 任务 | weighted138 | exchange138 | global50 |', '|---|---:|---:|---:|']
    for task in protocol['tasks']:
        if not any(r['task'] == task for r in matched[analysis.CANDIDATE]):
            continue
        cells = []
        for method in analysis.METHODS:
            subset = [r for r in matched[method] if r['task'] == task]
            cells.append(f"{sum(r['success'] for r in subset)}/{len(subset)}")
        text.append('| '+task+' | '+' | '.join(cells)+' |')
    text += ['', '差异主要在 hanging_mug（3/10、5/10、6/10）和 click_alarmclock（6/10、6/10、8/10）。weighted138在open_laptop比两对照多成功1个，在已完成handover8个中比exchange多成功1个。', '',
        '另外单独报告完整9任务×10个场景的配对分析（completed_tasks/），避免把8个handover与10个其他任务混成宏平均。其weighted138−exchange为−1.11个百分点，任务→episode bootstrap探索95%区间[−7.78,+4.44]；对global50为−5.56个百分点，区间[−15.56,+2.22]。已完成任务子集并非预先独立验证集，这些区间不证明等效或非劣效。', '',
        '这轮结果仍不能验证动态预算；候选是冻结静态138调用调度。时延来自不同GPU分配与不同轨迹，仅作描述，不能用于同机加速结论。', '',
        '本审计没有提交、终止或修改旧作业。后续新恢复若被授权，应另存新操作目录，并只补齐22个缺失场景。', '',
        '复算：`python audit_runs/weighted138_status_20261107_v1/audit.py`。原平台快照在platform/；完整来源指纹与缺失清单在SUMMARY.json；逐episode结果在partial/EPISODES.csv。', '']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(text))
    outputs = [ROOT/'SUMMARY.json', ROOT/'REPORT_ZH.md', *list((ROOT/'partial').glob('*')), *list((ROOT/'completed_tasks').glob('*'))]
    common.write(ROOT/'AUDIT_COMPLETE.json',dict(complete_audit=True,complete_experiment=False,
        source_sha256=source_pins,files={str(p): common.sha(p) for p in outputs if p.is_file()}))
    print('AUDIT_COMPLETE',len(keys),summary['matched_methods'])


if __name__ == '__main__':
    main()
