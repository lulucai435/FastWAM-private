"""Paired factorial analysis; no fitting or online-policy claims from the test cohort."""
import csv
from pathlib import Path
import numpy as np
from job_support import ROOT, read, dump, sha


def interaction(base, video, action, both):
    # Work in float64, not BF16/FP16: cancellation is the quantity of interest.
    b, v, a, c = [np.asarray(x, dtype=np.float64)[:8] for x in (base, video, action, both)]
    ev, ea, ec = v-b, a-b, c-b
    linear = ev+ea
    residual = ec-linear
    return dict(interaction_rmse8=float(np.sqrt(np.mean(residual**2))),
        video_mse8=float(np.mean(ev**2)), action_mse8=float(np.mean(ea**2)),
        combined_mse8=float(np.mean(ec**2)),
        additive_prediction_mse8=float(np.mean(linear**2)),
        excess_over_additive_mse8=float(np.mean(ec**2)-np.mean(linear**2)),
        error_alignment_term8=float(2*np.mean(ev*ea)),
        action_change_under_stale_rmse8=float(np.sqrt(np.mean((c-v)**2))))


def stats(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                p90=float(np.quantile(a, .9)), maximum=float(a.max()))


def episode_ci(rows, key):
    episodes = sorted({r['episode'] for r in rows})
    values = np.array([np.mean([r[key] for r in rows if r['episode']==e]) for e in episodes])
    rng = np.random.default_rng(20261024)
    boot = values[rng.integers(len(values), size=(5000, len(values)))].mean(axis=1)
    return dict(episode_macro_mean=float(values.mean()),
                bootstrap95=list(map(float, np.quantile(boot, [.025, .975]))),
                episodes=len(values), descriptive_only=True)


def main():
    records = read(ROOT/'INPUTS.json')
    results, actions, rows, metadata, coarse = {}, {}, {}, {}, {}
    native = None
    for kind in ('full', 'global25', 'global50'):
        p = Path(read(ROOT/'jobs'/kind/'RESULT.json')['attempt'])
        receipt = read(p/'COMPLETE.json')
        assert receipt['job_manifest_sha256'] == sha(ROOT/'jobs'/kind/'manifest.json')
        for f, digest in receipt['files'].items():
            assert sha(p/f) == digest, f
        with np.load(p/'native_actions.npz') as z:
            ref = {k:z[k].copy() for k in z.files}
        if native is None:
            native = ref
        else:
            assert ref.keys() == native.keys()
            assert all(np.array_equal(ref[k], native[k]) for k in native), 'Cross-job native mismatch'
        with np.load(p/'actions.npz') as z:
            actions[kind] = {k:z[k].copy() for k in z.files}
        with (p/'rows.csv').open() as f:
            raw = list(csv.DictReader(f))
        with (p/'coarse.csv').open() as f:
            coarse[kind] = list(csv.DictReader(f))
        assert len(coarse[kind]) == 409*4
        assert len(raw) == 409*4*3
        assert len({(r['method'], r['state_id'], r['repeat']) for r in raw}) == len(raw)
        collapsed = []
        for period in range(1, 5):
            for s in records:
                selected = [r for r in raw if int(r['period'])==period and int(r['state_id'])==s['id']]
                assert len(selected) == 3
                item = dict(selected[0])
                for k in ('state_id', 'period', 'task', 'episode', 'cache_age'):
                    item[k] = int(item[k])
                for k in ('rmse8', 'rmse32', 'max_abs', 'image_drift', 'proprio_drift'):
                    item[k] = float(item[k])
                item['wall_ms'] = float(np.median([float(r['wall_ms']) for r in selected]))
                item['refresh'] = item['refresh'] == 'True'
                collapsed.append(item)
        rows[kind] = collapsed
        metadata[kind] = read(p/'runtime_config.json')
        results[kind] = dict(attempt=str(p), complete_sha256=sha(p/'COMPLETE.json'))
    assert len({(m['gpu'], m['torch'], m['cuda'], m['cudnn']) for m in metadata.values()}) == 1
    summary = {}
    for kind, rr in rows.items():
        for period in range(1, 5):
            subset = [r for r in rr if r['period']==period]
            key = f'{kind}_p{period}'
            summary[key] = dict(
                **{k:stats([r[k] for r in subset]) for k in ('wall_ms', 'rmse8', 'rmse32', 'max_abs')},
                fresh_calls=sum(r['refresh'] for r in subset),
                per_task={str(t):{k:stats([r[k] for r in subset if r['task']==t])
                    for k in ('wall_ms', 'rmse8')} for t in range(12)})
            summary[key]['wall_ratio_to_same_job_fresh'] = summary[key]['wall_ms']['mean']/np.mean(
                [r['wall_ms'] for r in rr if r['period']==1])
            summary[key]['separate_instrumented_cuda_ms'] = {
                label:stats([float(r[label]) for r in coarse[kind] if r['method']==f'p{period}'])
                for label in ('image_vae_ms','video_prepare_ms','video_prefill_ms','action_ms')}
    interactions, interaction_summary = [], {}
    for kind in ('global25', 'global50'):
        for period in (2, 3, 4):
            selected = []
            for r in rows[kind]:
                if r['period'] != period:
                    continue
                sid = r['state_id']
                metrics = interaction(actions['full'][f'p1_{sid}'], actions['full'][f'p{period}_{sid}'],
                                      actions[kind][f'p1_{sid}'], actions[kind][f'p{period}_{sid}'])
                item = dict(action=kind, period=period, state_id=sid, episode=r['episode'],
                    task=r['task'], refresh=r['refresh'], cache_age=r['cache_age'],
                    image_drift=r['image_drift'], proprio_drift=r['proprio_drift'], **metrics)
                if r['refresh']:
                    assert metrics['interaction_rmse8'] == 0
                interactions.append(item)
                if not r['refresh']:
                    selected.append(item)
            key = f'{kind}_p{period}'
            keys = ['interaction_rmse8', 'excess_over_additive_mse8', 'error_alignment_term8',
                    'action_change_under_stale_rmse8']
            interaction_summary[key] = dict(reused_states=len(selected),
                **{k:dict(stats=stats([r[k] for r in selected]), **episode_ci(selected,k)) for k in keys},
                by_cache_age={str(age):stats([r['interaction_rmse8'] for r in selected if r['cache_age']==age])
                              for age in sorted({r['cache_age'] for r in selected})})
    # Static-method Pareto comparisons only. Statewise oracle selection is not a policy.
    pareto = []
    for name, x in summary.items():
        latency, error = x['wall_ms']['mean'], x['rmse8']['mean']
        dominated = any(y['wall_ms']['mean']<=latency and y['rmse8']['mean']<=error and
                        (y['wall_ms']['mean']<latency or y['rmse8']['mean']<error)
                        for other,y in summary.items() if other != name)
        if not dominated:
            pareto.append(name)
    dump(ROOT/'RESULTS.json', dict(sources=results, summary=summary, interactions=interaction_summary,
        static_pareto=pareto, sr_measured=False, trained_selector=False,
        interpretation='Nonzero interaction alone is not proof that joint scheduling improves SR/latency. MSE cross-terms from aligned independent errors are separated from non-additivity.'))
    dump(ROOT/'interaction_rows.json', interactions)
    lines = ['# FastWAM video/action factorial experiment', '',
        'Offline RoboTwin replay: 12 known tasks, 12 held-out episodes, 409 states. No SR or learned selector.',
        'Wall: per-state median of 3 repeats, then mean. Error: same-input native Full reference.', '',
        '| Action/video | Wall ms | RMSE first8 | P90 RMSE first8 | Fresh calls |',
        '|---|---:|---:|---:|---:|']
    for name,x in summary.items():
        lines.append(f"| {name} | {x['wall_ms']['mean']:.3f} | {x['rmse8']['mean']:.6f} | {x['rmse8']['p90']:.6f} | {x['fresh_calls']} / 409 |")
    lines += ['', 'Interaction: I = action(video stale, BAC) - action(video stale, Full) - action(video fresh, BAC) + action(video fresh, Full).',
              'Joint MSE exceeding the sum of individual MSEs can arise from error alignment alone; see the separate additive-error prediction and excess terms in RESULTS.json.',
              'Feature drifts are descriptive, computed outside timing. This does not measure a deployable selector or JEPA predictor.',
              'Action modes run on independently allocated GPUs of the same verified model/software. Between-worker contention can affect absolute latency; same-job fresh-normalized ratios are also reported.',
              'CUDA component spans come from a separate instrumented pass, not the normal wall measurement.']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('ANALYSIS_COMPLETE', ROOT/'RESULTS.json')


if __name__ == '__main__':
    import sys
    import fcntl
    if '--if-ready' in sys.argv and not all((ROOT/'jobs'/k/'RESULT.json').exists()
                                             for k in ('full','global25','global50')):
        print('ANALYSIS_PENDING_OTHER_JOBS', flush=True)
    else:
        with (ROOT/'.analysis.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            main()
