"""Post-hoc development analysis of action signals and conditional world gain.

Uses the completed, frozen 400-state collection. No simulator or GPU is used.
All splits and alpha=100 are inherited; no new validation claim is made.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'world_action_signal_discovery_20261111_v1'
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location('frozen_signal_analysis', SOURCE / 'analyze.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

GROUPS = {
    'baseline': (),
    'convergence': ('cached_convergence',),
    'revision': ('plan_revision',),
    'action_controls': ('cached_convergence', 'plan_revision'),
    'controls_denoise_world': ('cached_convergence', 'plan_revision', 'denoise_action'),
    'controls_temporal_world': ('cached_convergence', 'plan_revision', 'temporal_action'),
    'controls_hidden_world': ('cached_convergence', 'plan_revision', 'denoise_hidden'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    (ROOT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def compare(candidate, control):
    reference = {e['episode']: e for e in control['episodes']}
    entries = []
    for row in candidate['episodes']:
        other = reference[row['episode']]
        assert row['high_count'] == other['high_count']
        assert row['random_expected_distance'] == other['random_expected_distance']
        entries.append(dict(task=row['task'], episode=row['episode'],
                            gain=other['selected_distance'] - row['selected_distance']))
    tasks = {t: float(np.mean([e['gain'] for e in entries if e['task'] == t]))
             for t in sorted({e['task'] for e in entries})}
    absolute = old.macro(entries, 'gain')
    return dict(absolute_gain=absolute,
                random_normalized_gain_pp=100 * absolute / control['random_expected_distance'],
                improved_episodes=sum(e['gain'] > 1e-12 for e in entries),
                worsened_episodes=sum(e['gain'] < -1e-12 for e in entries),
                total_episodes=len(entries), task_absolute_gains=tasks,
                improved_tasks=sum(v > 1e-12 for v in tasks.values()))


def main():
    frozen = json.loads((SOURCE / 'analysis/RESULTS.json').read_text())
    # Persist choices before this follow-up reads feature/label values.
    save('SPEC.json', dict(source_manifest_sha256=sha(SOURCE / 'MANIFEST.json'),
         collection_receipt_sha256=sha(SOURCE / 'collection/COMPLETE.json'),
         original_analysis_sha256=sha(SOURCE / 'analysis/RESULTS.json'),
         script_sha256=sha(Path(__file__)), groups=GROUPS, alpha=100,
         primary_contrast='controls_denoise_world minus action_controls',
         status='post_hoc_development_not_independent_confirmation',
         limitation='All four scene3 development episodes were previously inspected.'))
    rows = old.load()
    train = [r for r in rows if r['scene_id'] in (0, 1, 2)]
    calibration = [r for r in rows if r['scene_id'] == 3]
    assert (len(train), len(calibration)) == (281, 103)
    old.GROUPS.update(GROUPS)
    results = {}
    for kind in GROUPS:
        result = {}
        for budget in (97, 138):
            folds = {}
            for split, key, values in [('held_scene', 'scene_id', (0, 1, 2)),
                    ('held_task', 'task', sorted({r['task'] for r in train}))]:
                scores = np.empty(len(train))
                for value in values:
                    fit_rows = [r for r in train if r[key] != value]
                    ix = [i for i, r in enumerate(train) if r[key] == value]
                    assert not {r['episode'] for r in fit_rows} & {train[i]['episode'] for i in ix}
                    model = old.fit(fit_rows, kind, budget)
                    scores[ix] = old.predict(model, [train[i] for i in ix])
                folds[split] = old.association(train, scores, budget)
            folds['calibration'] = old.association(calibration,
                    old.predict(old.fit(train, kind, budget), calibration), budget)
            for split, output in folds.items():
                output['relative_reduction_pct'] = (100 * output['same_count_advantage']
                                                    / output['random_expected_distance'])
                if kind in ('baseline', 'action_controls'):
                    target = frozen['models'][kind][str(budget)][split]
                    assert np.isclose(output['selected_distance'], target['selected_distance'], rtol=0, atol=1e-12)
            result[str(budget)] = folds
        results[kind] = result
    contrasts = {kind: {b: {s: compare(v, results['action_controls'][b][s]) for s, v in outputs.items()}
                        for b, outputs in result.items()}
                 for kind, result in results.items() if kind != 'action_controls'}
    save('RESULTS.json', dict(models=results, versus_action_controls=contrasts,
        original_controls_reproduced=True, train_episodes=12, calibration_episodes=4,
        limitations=['Post-hoc exploratory analysis on previously inspected development data.',
            'Scores are ranked using the whole episode; this is not an online budget rule.',
            'All inputs come from teacher165; action mismatch is not SR or causal control value.',
            '138/165 uses the same high-count allocation as97/165, not the same mean compute.',
            'No deployment overhead, uncertainty guarantee or SR improvement established.']))
    lines = ['# 动作信号拆分与世界信号增量', '',
        '使用原400状态，保留281个训练有效plan与103个开发校准plan。固定alpha=100，沿用完整轨迹分组留场景/留任务；原baseline与action_controls数值复现通过。', '',
        '这是看过第一轮结果后的探索，不是独立确认。所有方法都包含原baseline41。百分比表示在同一轨迹分配相同数量高预算时，相对随机分配减少的动作偏差；不是成功率，也不是速度。', '']
    for budget in ('97', '138'):
        lines += [f'## {budget}相对165', '',
            '| 特征组合 | 留场景偏差降低% | 留任务偏差降低% | 开发校准偏差降低% |', '|---|---:|---:|---:|']
        for kind, result in results.items():
            v = [result[budget][s]['relative_reduction_pct'] for s in ('held_scene', 'held_task', 'calibration')]
            lines.append(f'| {kind} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} |')
        lines += ['', '世界去噪信号加入动作控制后的增量：', '']
        for split in ('held_scene', 'held_task', 'calibration'):
            c = contrasts['controls_denoise_world'][budget][split]
            lines.append(f"- {split}: 随机偏差归一化增量{c['random_normalized_gain_pp']:+.2f}个百分点；{c['improved_episodes']}/{c['total_episodes']}轨迹改善，{c['worsened_episodes']}条变差；{c['improved_tasks']}/4任务改善。")
        lines.append('')
    lines += ['138/165沿用97/165的高预算次数占比，因此两节平均计算量不同，不能直接据此选部署预算。', '',
              '下一步需要让规则在每个plan到来时仅凭当前与历史信息选择预算。完整episode排序的正向结果只支持继续开发规则。']
    (ROOT / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')
    save('COMPLETE.json', dict(status='complete', files={n: sha(ROOT / n) for n in ('SPEC.json', 'RESULTS.json', 'REPORT_ZH.md')}))
    print((ROOT / 'REPORT_ZH.md').read_text())


if __name__ == '__main__':
    main()
