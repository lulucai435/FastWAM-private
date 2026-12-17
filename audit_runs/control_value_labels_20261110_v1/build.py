"""Join paired control outcomes with strictly pre-decision features, without fitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
FEATURE_WIDTHS = dict(input=14, prefix=19, motion=8, temporal_raw=2, world_raw=2, residual_raw=2)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def labels(high, low):
    """A vector outcome: failure timeout is never treated as time-to-success."""
    both_success = high['success'] and low['success']
    return dict(success_delta=int(high['success']) - int(low['success']),
                steps_saved_by_high_if_both_success=low['final_steps'] - high['final_steps'] if both_success else None,
                both_success=bool(both_success), both_failure=not (high['success'] or low['success']),
                same_success_is_observed_tie_not_proof_of_zero_value=True)


def features(meta):
    assert meta['before_any_suffix_labels'] and meta['history_valid']
    assert set(meta['features']) == set(FEATURE_WIDTHS)
    result = {}
    for name, width in FEATURE_WIDTHS.items():
        x = np.asarray(meta['features'][name], dtype=float)
        assert x.shape == (width,) and np.isfinite(x).all()
        result[name] = x.tolist()
    for name in ('temporal', 'world', 'residual'):
        a, b = result[name + '_raw']
        result[name + '_ratio'] = a / max(b, 1e-8)
    return result


def progress_at(fork, offset):
    target = fork['case']['plan_index'] + offset
    found = [x for x in fork['progress_trace'] if x['plan_index'] == target]
    # No invented distance/contact value after early termination.
    return found[0] if found else None


def build(source, out):
    assert not (out / 'COMPLETE.json').exists(), 'Use a new output directory for a new dataset snapshot'
    receipt_path = source / 'results/COMPLETE.json'
    receipt = read(receipt_path)
    assert receipt['manifest_sha256'] == sha(source / 'MANIFEST.json')
    pins = {str(receipt_path): sha(receipt_path), str(source / 'MANIFEST.json'): sha(source / 'MANIFEST.json')}
    for path, digest in receipt['files'].items():
        assert sha(path) == digest, path
        pins[path] = digest
    protocol = read(source / 'PROTOCOL.json')
    continuation = protocol.get('continuation_budget', 165)
    methods = protocol['methods']
    rows = []
    for task, cases in read(source / 'COHORT.json')['cases'].items():
        for c in cases:
            pair = []
            for method in methods:
                p = source / 'runs' / task / method / 'forks' / f'{c["case_id"]:04d}.json'
                assert sha(p) == receipt['evidence'][str(p)]
                pins[str(p)] = sha(p)
                f = read(p)
                assert f['case'] == c and f['branch_reached']
                assert sha(f['actions_path']) == f['actions_sha256']
                pins[f['actions_path']] = f['actions_sha256']
                pair.append(f)
            high, low = pair
            assert high['branch_snapshot_sha256'] == low['branch_snapshot_sha256']
            fp = Path(c['feature_file']); lp = Path(c['label_file'])
            meta = read(fp); lab = read(lp)
            assert lab['features_sha256'] == sha(fp)
            assert (meta['task'], meta['scene_id'], meta['plan_index']) == (task, c['scene_id'], c['plan_index'])
            pins[str(fp)] = sha(fp); pins[str(lp)] = sha(lp)
            with np.load(high['actions_path'], allow_pickle=False) as a:
                delta = a['action165'][:8] - a['action97'][:8]
                action_delta = dict(rmse8=float(np.sqrt(np.mean(delta ** 2))),
                                    gripper_rmse8=float(np.sqrt(np.mean(delta[:, [6, 13]] ** 2))),
                                    arm_joint_rmse8=float(np.sqrt(np.mean(np.delete(delta, [6, 13], axis=1) ** 2))))
            rows.append(dict(task=task, scene_id=c['scene_id'], case_id=c['case_id'],
                             group=f'{task}:{c["scene_id"]}', branch_plan=c['plan_index'],
                             continuation_budget=continuation, selection_stratum=c['stratum'],
                             labels=labels(high, low), online_features=features(meta),
                             diagnostics_only=dict(rmse_gain=c['gain'], action_delta=action_delta,
                                 simulator_branch_progress=high['branch_progress'],
                                 progress_by_plan_offset={str(k): dict(high=progress_at(high, k), low=progress_at(low, k)) for k in (1, 2, 4)},
                                 high_final_progress=high['final_progress'], low_final_progress=low['final_progress']),
                             source_high=str(source / 'runs' / task / methods[0] / 'forks' / f'{c["case_id"]:04d}.json'),
                             source_low=str(source / 'runs' / task / methods[1] / 'forks' / f'{c["case_id"]:04d}.json')))
    counts = {str(v): sum(r['labels']['success_delta'] == v for r in rows) for v in (-1, 0, 1)}
    summary = dict(rows=len(rows), independent_scene_groups=len({r['group'] for r in rows}),
                   continuation_budget=continuation, success_delta_counts=counts,
                   rmse_positive_but_high_loses=sum(r['diagnostics_only']['rmse_gain'] > 0 and r['labels']['success_delta'] < 0 for r in rows),
                   predictor_fitted=False, confirmation_accessed=False,
                   training_status='insufficient_control_label_support' if not counts['1'] or not counts['-1'] else 'requires_grouped_validation',
                   scope='Post-hoc development labels on RMSE-selected points; not a learned policy evaluation.')
    write(out / 'DATASET.json', dict(rows=rows, summary=summary,
          feature_policy='Only online_features may enter a future predictor. diagnostics_only and labels are excluded.',
          estimand='Observed Y(current165, continuation)-Y(current97, continuation) at an identical teacher165-prefix state. One deterministic pair, not an expected effect over noise.'))
    with (out / 'LABELS.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task', 'scene', 'plan', 'continuation', 'success_delta', 'steps_saved_high_both_success', 'rmse_gain_diagnostic'])
        for r in rows:
            writer.writerow([r['task'], r['scene_id'], r['branch_plan'], continuation, r['labels']['success_delta'],
                             r['labels']['steps_saved_by_high_if_both_success'], r['diagnostics_only']['rmse_gain']])
    lines = ['# 实际控制收益标签', '',
             f'已构建 {len(rows)} 对标签，来自 {summary["independent_scene_groups"]} 条开发轨迹；后续固定预算 {continuation}。', '',
             '主标签为同一状态下“当前165的最终成功标志 − 当前97的最终成功标志”。它记录这一次固定噪声下的干预结果，不等于跨噪声的期望收益。',
             '辅助标签保留为向量：仅两臂都成功时比较完成步数；固定后续plan偏移处记录任务进展。失败超时不当作完成时间，不把不同任务的距离和接触数强行加权成一个分数。', '',
             f'高预算独有成功 {counts["1"]} 对；低预算独有成功 {counts["-1"]} 对；最终成功标志相同 {counts["0"]} 对。',
             f'其中 {summary["rmse_positive_but_high_loses"]} 对出现RMSE偏好高预算、控制结果偏好低预算。', '',
             'online_features只包含原先在33次公共前缀之后、候选后缀之前记录的proprio、前缀统计、motion和世界读取信号。',
             '真实接触、目标距离、两档最终动作差异、RMSE以及rollout结果全部隔离在diagnostics_only或labels中；不能作为在线输入。无接触时距离保持null，不填成0。', '',
             '当前不拟合新预测器：样本少、分叉点由RMSE选择、同一轨迹内样本相关，且缺少高预算独有成功。现有特征不能据此宣称有效。',
             '下一轮保持相同12个状态和当前97/165干预，将后续统一改为97；与本轮后续165作交叉比较，检查控制价值是否依赖后续策略。这仍是开发机制实验，状态来自165前缀，不能冒充97策略实际访问状态的分布。']
    (out / 'REPORT_ZH.md').write_text('\n\n'.join(lines) + '\n')
    write(out / 'COMPLETE.json', dict(source_files=pins, builder_sha256=sha(__file__),
                                     files={str(out / n): sha(out / n) for n in ('DATASET.json', 'LABELS.csv', 'REPORT_ZH.md')}))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=AUDITS / 'control_value_fork_20261110_v1')
    parser.add_argument('--out', type=Path, default=ROOT / 'continuation165')
    args = parser.parse_args()
    build(args.source.resolve(), args.out.resolve())
