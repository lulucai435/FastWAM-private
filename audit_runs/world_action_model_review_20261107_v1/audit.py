"""Read-only audit of completed 8-state world/action model screening."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'world_action_model_20261107_v1'
RUN = SOURCE / 'attempts/attempt1'


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def error(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    assert d.shape == (32, 14) and np.isfinite(d).all()
    return dict(rmse8=float(np.sqrt(np.mean(d[:8]**2))), rmse32=float(np.sqrt(np.mean(d**2))),
                max_abs8=float(np.abs(d[:8]).max()), max_abs=float(np.abs(d).max()))


def main():
    files = {}
    def pin(p):
        files[str(p)] = sha(p)
    manifest = read(SOURCE/'MANIFEST.json')
    for p, expected in manifest['files'].items():
        assert sha(p) == expected, p
    pin(SOURCE/'MANIFEST.json')
    final = read(RUN/'COMPLETE.json')
    assert final['states'] == 8 and final['manifest_sha256'] == sha(SOURCE/'MANIFEST.json')
    for name, expected in final['files'].items():
        assert sha(RUN/name) == expected, name
        pin(RUN/name)
    pin(RUN/'COMPLETE.json')
    assert (SOURCE/'jobs/attempt1/exit_code.txt').read_text().strip() == '0'
    pin(SOURCE/'jobs/attempt1/exit_code.txt')
    results = read(RUN/'RESULTS.json')
    cohort = read(SOURCE/'COHORT.json')['states']
    states = []
    error_checks = 0
    for state in cohort:
        folder = RUN/'states'/f"state_{state['id']:05d}"
        receipt = read(folder/'COMPLETE.json')
        assert receipt['manifest_sha256'] == sha(SOURCE/'MANIFEST.json')
        assert receipt['state_id'] == state['state_id']
        for name, expected in receipt['files'].items():
            assert sha(folder/name) == expected
            pin(folder/name)
        pin(folder/'COMPLETE.json')
        metric = read(folder/'metrics.json')
        assert metric['state'] == state
        checks = metric['checks']
        for flag in ['captured_native_exact','inputs_immutable','native_after_exact',
                     'no_capture_during_timing','no_compile_during_timing']:
            assert checks[flag], flag
        assert all(checks['cache_reset_exact'].values())
        assert all(checks['graph_vs_compiled_exact'].values())
        for gate in checks['numerical_gates']:
            assert gate['passed'] and gate['rmse32'] <= .02 and gate['max_abs'] <= .25
        with np.load(folder/'actions.npz', allow_pickle=False) as actions:
            assert all(actions[key].shape == (32, 14) and np.isfinite(actions[key]).all() for key in actions.files)
            for name in checks['graph_vs_compiled_exact']:
                np.testing.assert_array_equal(actions['graph__'+name], actions['compiled__'+name])
                e = error(actions['compiled__'+name], actions['eager__'+name])
                assert e['rmse32'] <= .02 and e['max_abs'] <= .25
            for row in metric['rows']:
                for reference, stored in row['errors'].items():
                    actual = error(actions['graph__'+row['arm']], actions['graph__'+reference])
                    for key in actual:
                        assert np.isclose(actual[key], stored[key], rtol=1e-13, atol=1e-15)
                        error_checks += 1
                for timing in row['timing'].values():
                    x = np.asarray(timing['samples'])
                    assert len(x) == 7 and np.isfinite(x).all() and (x > 0).all()
                    assert np.median(x) == timing['median']
            rows = {r['arm']:r for r in metric['rows']}
            for name, reads in [('worldcache2_terminal',180),('worldcache4_terminal',120)]:
                assert rows[name]['actual_counts'] == dict(block=300,joint=0,world=reads,action=300,world_cache_hit=300-reads)
            assert rows['global50']['actual_counts']['block'] == 165
            assert rows['exchange138']['actual_counts']['block'] == 138
            assert rows['no_mask_full']['actual_counts'] == dict(block=300,joint=300,world=0,action=0,world_cache_hit=0)
            for name, stored in metric['numerical_floor'].items():
                actual = error(actions['graph__'+name],actions['graph__native_full'])
                assert actual == stored
        states.append(metric)
    summary = {}
    per_state = []
    base = results['aggregate']['no_mask_full']
    for arm in ['worldcache2_terminal','worldcache4_terminal']:
        deltas, ranges_full, ranges_action = [], [], []
        action_wins = wall_wins = 0
        rows_out = []
        for s in states:
            rows = {r['arm']:r for r in s['rows']}
            a, b = rows[arm], rows['no_mask_full']
            aw, bw = [np.asarray(r['timing']['model_wall']['samples']) for r in (a,b)]
            d = aw-bw; deltas.extend(d.tolist())
            action_delta = a['timing']['action_wall']['median'] - b['timing']['action_wall']['median']
            wall_delta = a['timing']['model_wall']['median'] - b['timing']['model_wall']['median']
            action_wins += action_delta < 0; wall_wins += wall_delta < 0
            for r in (a,b):
                ranges_full.append(float(np.ptp(r['timing']['model_wall']['samples'])))
                ranges_action.append(float(np.ptp(r['timing']['action_wall']['samples'])))
            rows_out.append(dict(state_id=s['state']['state_id'],task=s['state']['task_name'],
                action_median_delta_ms=action_delta,model_median_delta_ms=wall_delta,
                same_round_model_delta_ms=d.tolist(),same_round_faster=int((d<0).sum())))
        a = results['aggregate'][arm]
        summary[arm] = dict(action_wall_ms=a['mean_state_median_ms']['action_wall'],
            full_wall_ms=a['mean_state_median_ms']['model_wall'],
            action_wall_reduction=1-a['mean_state_median_ms']['action_wall']/base['mean_state_median_ms']['action_wall'],
            full_wall_reduction=1-a['mean_state_median_ms']['model_wall']/base['mean_state_median_ms']['model_wall'],
            faster_action_states=int(action_wins),faster_full_wall_states=int(wall_wins),
            faster_full_wall_same_round_pairs=int((np.asarray(deltas)<0).sum()),same_round_pairs=56,
            same_round_delta_mean_ms=float(np.mean(deltas)),same_round_delta_median_ms=float(np.median(deltas)),
            same_round_delta_iqr_ms=np.percentile(deltas,[25,75]).tolist(),
            mean_within_state_full_wall_range_ms=float(np.mean(ranges_full)),
            mean_within_state_action_wall_range_ms=float(np.mean(ranges_action)),
            per_state=rows_out)
    result = dict(status='audited_complete', source_pins_verified=len(manifest['files']),
        states_verified=8,recomputed_scalar_action_error_checks=error_checks,
        receipts_verified=True,graph_arrays_equal_compiled=True,recorded_gpu_checks_passed=True,
        world_branch_counts_verified=True,baseline=base,comparisons=summary,
        decision='No observed end-to-end gain; does not pass predeclared expansion gate. Do not expand SR for this implementation.',
        interpretation='Measured full-call time is noisy; do not infer intrinsic cache slowdown or attribute all excess to upstream overhead.',
        source_sha256=files)
    (ROOT/'AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines=['# 世界读取整模型筛查独立复核', '',
        '8状态与最终结果收据均通过哈希检查，130项来源一致；从保存的动作重新计算576项误差标量，与报告一致。GPU记录的数值、实际分支调用、缓存重置和图一致性门禁通过，graph与compiled动作数组逐位一致。', '',
        '| 方法 | action wall ms | 相对no-mask下降 | 完整调用wall ms | 相对no-mask下降 | action更快状态 | 完整wall更快状态 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,s in summary.items():
        lines.append(f"| {arm} | {s['action_wall_ms']:.3f} | {s['action_wall_reduction']:.2%} | {s['full_wall_ms']:.3f} | {s['full_wall_reduction']:.2%} | {s['faster_action_states']}/8 | {s['faster_full_wall_states']}/8 |")
    lines += ['', '精确mixed-attention no-mask基线的action/完整wall分别为36.382/129.397 ms。两种缓存在8/8状态的动作循环中都略快，但平均仅节省0.209/0.692 ms；没有兑现微基准的11%/21%整attention收益到整动作循环，更没有观察到完整推理收益。', '',
        '完整调用单轮差异远大于这点action收益。按同状态同轮配对，缓存2仅15/56次比no-mask快，缓存4为23/56；配对差值中位数为+4.492/+3.683 ms。两种比较中，每状态7轮完整wall的平均极差约28.3/31.4 ms，而action wall约0.286/0.284 ms。各臂已经交错，但每状态完整调用仅7个样本，不能将平均慢3%–5%解释为缓存实现必然造成等幅额外开销。', '',
        '完整wall包含输入搬运、原生图像/文本/video prefill、动作循环和CPU输出；单独动作计时处于另一执行上下文。缺少各上游阶段的同次调用计时，不能直接相减并断言原因是某个模块；系统噪声、调度/频率、分配和缓存状态等都尚未隔离。可靠结论是当前实现未显示端到端收益，而不是证明world缓存在所有实现中均更慢。', '',
        'no-mask相对native的前8动作RMSE本身约0.002254，fresh split也有同量级BF16底噪。缓存相对native约0.002215/0.002281，并不能据稍小的数值宣称缓存改善动作；缓存相对fresh-split误差约0.002413/0.002518，且各有3/8状态被标记底噪混杂。数学等价的后端变化已有不容忽略的数值影响。', '',
        '按预先设定的继续条件，这轮未通过扩大门槛：不应继续为当前world-only缓存追加SR或大规模样本。global50/exchange在同机动作循环为21.125/17.827 ms，完整wall为120.256/117.991 ms，更值得保留为部署参考；它们的控制质量仍须独立SR评估。', '',
        '此结论适用于当前8个已曝光development状态与当前实现，不是新任务泛化、全体WAM结构或所有异步刷新方案的否定。', '',
        '复算：`python audit_runs/world_action_model_review_20261107_v1/audit.py`。逐状态配对样本、完整检查和来源见AUDIT.json。', '']
    (ROOT/'REPORT_ZH.md').write_text('\n'.join(lines))
    print(json.dumps({'states_verified':8,'scalar_error_checks':error_checks,'comparisons':{k:{a:b for a,b in v.items() if a!='per_state'} for k,v in summary.items()}},ensure_ascii=False))


if __name__=='__main__':
    main()
