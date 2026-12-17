"""Frozen candidate selection, held-out audit, raw aggregates and research report."""
import argparse
from pathlib import Path
import numpy as np
from protocol import (ROOT, states, read, dump, sha, csv_write, csv_read, verified, seal,
                      load_schedule, FRACTIONS, gate, identity)


def error_summary(rows):
    a=np.array([r['rmse'] for r in rows],dtype=float)
    assert len(a)==36 and np.isfinite(a).all() and all(r['finite'] for r in rows)
    return dict(mean_rmse=float(a.mean()),p90_rmse=float(np.percentile(a,90)),
                max_rmse=float(a.max()),max_abs=max(float(r['max_abs']) for r in rows))


def measured(folder,split):
    receipt=verified(folder); assert receipt
    raw=csv_read(folder/'latency_results.csv'); coarse=csv_read(folder/'action_latency_results.csv')
    expected={str(s['id']) for s in states(split)}
    for rows,reps in [(raw,5),(coarse,2)]:
        assert len(rows)==36*reps
        assert {(r['state_id'],int(r['repeat'])) for r in rows}=={(s,k) for s in expected for k in range(reps)}
    runtime=read(folder/'runtime_config.json')
    assert runtime['status']=='complete' and runtime['split']==split
    assert runtime['dynamo_before_timing']==runtime['dynamo_after_timing'] and not runtime['graph_breaks']
    checks=read(folder/'numerical_checks.json')
    paired=[c for c in checks if c['check']=='paired_full_eager']
    assert len(paired)==36 and {str(c['state_id']) for c in paired}==expected
    if runtime['mode']=='compile_graph':
        same=[c for c in checks if c['check']=='same_schedule_eager']
        assert len(same)==36 and {str(c['state_id']) for c in same}==expected
        fresh=[c for c in checks if c['check'].startswith('fresh_')]
        assert {c['check'] for c in fresh}=={'fresh_noise','fresh_observation'}
        assert all(c['finite'] and c['max_abs']<=.25 and c['rmse']<=.02 for c in same+fresh)
    if runtime['schedule_method']=='full':
        assert all(c['finite'] and c['max_abs']<=.25 and c['rmse']<=.02 for c in paired)
    wall=np.array([float(r['wall_ms']) for r in raw]); action=np.array([float(r['action_dit_ms']) for r in coarse])
    assert np.isfinite(wall).all() and (wall>0).all() and np.isfinite(action).all() and (action>0).all()
    stats=dict(method=runtime['method'],split=split,mode=runtime['mode'],schedule_method=runtime['schedule_method'],
        fraction=runtime['fraction'],wall_mean_ms=float(wall.mean()),wall_median_ms=float(np.median(wall)),
        wall_p90_ms=float(np.percentile(wall,90)),action_mean_ms=float(action.mean()),
        action_median_ms=float(np.median(action)),action_p90_ms=float(np.percentile(action,90)),
        **error_summary(paired),gpu_inventory=runtime['gpu_inventory'],
        setup_warmup_seconds=runtime['setup_warmup_seconds'],capture_setup_seconds=runtime['capture_setup_seconds'],
        peak_allocated_gib=runtime['steady_peak_allocated_bytes']/2**30,
        peak_reserved_gib=runtime['steady_peak_reserved_bytes']/2**30)
    # Independently verify numerical records against the saved action arrays.
    reference=np.load(folder.parent/'eager_full'/'actions.npz',allow_pickle=False)
    actions=np.load(folder/'actions.npz',allow_pickle=False)
    assert set(reference.files)==set(actions.files)==expected
    for c in paired:
        a=actions[str(c['state_id'])]; b=reference[str(c['state_id'])]
        assert a.shape==b.shape==(32,14) and np.isfinite(a).all()
        delta=a.astype(np.float64)-b.astype(np.float64)
        for k,v in [('rmse',np.sqrt(np.mean(delta**2))),('mean_abs',np.abs(delta).mean()),('max_abs',np.abs(delta).max())]:
            assert np.isclose(float(c[k]),v,rtol=2e-6,atol=1e-8),(folder,k)
    return stats,raw,coarse,checks,runtime


def select(attempt):
    assert verified(attempt/'schedules') and verified(attempt/'errors'/'validation')
    out=attempt/'selection'
    out.mkdir(exist_ok=False)
    root=attempt/'benchmarks'/'validation'
    full=measured(root/'compile_graph_full','validation')[0]
    comparisons=[]
    for f in [25,50]:
        fixed=measured(root/f'compile_graph_fixed_{f}','validation')[0]
        acs=measured(root/f'compile_graph_global_{f}','validation')[0]
        assert fixed['gpu_inventory']==acs['gpu_inventory']==full['gpu_inventory']
        result=gate(acs,fixed,acs['wall_mean_ms'],full['wall_mean_ms'])
        comparisons.append(dict(fraction=f,**result,acs=acs,fixed=fixed))
    eligible=[x for x in comparisons if x['passed']]
    winner=min(eligible,key=lambda x:(x['acs']['wall_mean_ms'],x['acs']['mean_rmse'],x['fraction'])) if eligible else None
    candidate=None if winner is None else dict(method='global',fraction=winner['fraction'],
        schedule_sha256=read(attempt/'schedules'/f"global_{winner['fraction']}.json")['schedule_sha256'],
        selection_split='validation')
    dump(out/'candidate.json',dict(candidate=candidate,comparisons=comparisons,
        policy='mean RMSE <=0.70 Fixed; P90 RMSE <= Fixed; wall <=0.90 same-allocation Full',
        interpretation='Offline engineering screening only; not a closed-loop quality threshold',
        schedule_receipt_sha256=sha(attempt/'schedules'/'COMPLETE.json')))
    seal(out,['candidate.json'],candidate=candidate,test_read=False)
    print('CANDIDATE',candidate,flush=True)


def feature_report(attempt,plots):
    import matplotlib.pyplot as plt
    profiles={}; rows=[]; index=[]
    for split in ['calibration','validation','test']:
        if not (attempt/'features'/split).exists(): continue
        for s in states(split):
            d=attempt/'features'/split/f"state_{s['id']:03d}"
            receipt=verified(d); assert receipt
            index.append(dict(split=split,state_id=s['id'],task_index=s['task_index'],
                phase=s['rollout_phase'],input_sha256=s['observation_sha256'],
                directory=str(d.relative_to(attempt)),receipt_sha256=sha(d/'COMPLETE.json'),
                files=receipt['files']))
            with np.load(d/'similarities.npz',allow_pickle=False) as a:
                profiles[s['id']]={k:a[k].copy() for k in a.files}
            for l in range(30):
                for anchor in range(9):
                    for target in range(anchor+1,10):
                        row=dict(split=split,state_id=s['id'],task_index=s['task_index'],phase=s['rollout_phase'],
                                 layer=l,anchor_step=anchor,target_step=target,gap=target-anchor)
                        row.update({k:float(profiles[s['id']][k][l,anchor,target])
                            for k in ['cosine','relative_l1','relative_rmse','absolute_l1','absolute_rmse','norm_ratio']})
                        row['target_low_norm']=bool(profiles[s['id']]['low_norm'][l,target])
                        rows.append(row)
    dump(attempt/'feature_index.json',index)
    csv_write(attempt/'residual_metrics.csv',rows)
    cal=states('calibration')
    cal_mean=np.mean([profiles[s['id']]['cosine'] for s in cal],axis=0)
    stability=[]
    upper=np.triu_indices(10,1)
    for split in ['calibration','validation','test']:
        if not (attempt/'features'/split).exists(): continue
        for s in states(split):
            profile=profiles[s['id']]['cosine']
            task_mean=np.mean([profiles[c['id']]['cosine'] for c in cal if c['task_index']==s['task_index']],axis=0)
            for l in range(30):
                stability.append(dict(split=split,state_id=s['id'],task_index=s['task_index'],phase=s['rollout_phase'],layer=l,
                    mean_temporal_cosine=float(profile[l][upper].mean()),
                    profile_rmse_vs_global_calibration=float(np.sqrt(np.mean((profile[l][upper]-cal_mean[l][upper])**2))),
                    profile_rmse_vs_task_calibration=float(np.sqrt(np.mean((profile[l][upper]-task_mean[l][upper])**2)))))
    csv_write(attempt/'profile_stability.csv',stability)
    figure,axes=plt.subplots(1,2,figsize=(12,5))
    adj=np.stack([cal_mean[:,i,i+1] for i in range(9)],axis=1)
    rel=np.mean([profiles[s['id']]['relative_rmse'] for s in cal],axis=0)
    adj_rel=np.stack([rel[:,i,i+1] for i in range(9)],axis=1)
    for ax,data,title in zip(axes,[adj,adj_rel],['Calibration adjacent-step residual cosine','Calibration adjacent-step relative residual error']):
        im=ax.imshow(data,aspect='auto',origin='lower'); figure.colorbar(im,ax=ax)
        ax.set(title=title,xlabel='Target step (1–9, zero based)',ylabel='Layer'); ax.set_xticks(range(9),range(1,10))
    figure.tight_layout(); figure.savefig(plots/'residual_heatmap.png',dpi=160); plt.close(figure)
    # Sample variation and independent-episode shifts are visualized, not just averaged away.
    figure,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,field,title in [(axes[0],'profile_rmse_vs_global_calibration','Across task/phase profiles'),
                           (axes[1],'mean_temporal_cosine','Temporal residual similarity')]:
        groups=[];labels=[]
        for split in ['calibration','validation','test']:
            for phase in ['early','middle','late']:
                part=[r[field] for r in stability if r['split']==split and r['phase']==phase]
                if part: groups.append(part);labels.append(f'{split[:3]}\n{phase}')
        ax.boxplot(groups,labels=labels,showfliers=False); ax.set(title=title,ylabel=field)
    figure.tight_layout(); figure.savefig(plots/'profile_stability.png',dpi=160); plt.close(figure)
    return stability


def report(attempt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assert verified(attempt/'selection') and verified(attempt/'schedules')
    assert verified(attempt/'errors'/'validation')
    selection=read(attempt/'selection'/'candidate.json'); candidate=selection['candidate']
    assert selection['schedule_receipt_sha256']==sha(attempt/'schedules'/'COMPLETE.json')
    if candidate:
        assert candidate['schedule_sha256']==load_schedule(
            attempt/'schedules'/f"global_{candidate['fraction']}.json")[1]
    else:
        assert not (attempt/'features'/'test').exists(), 'No candidate: test must remain unopened'
    plots=attempt/'plots'; plots.mkdir(exist_ok=True)
    errors=read(attempt/'errors'/'validation'/'errors.json')
    assert len(errors)==432
    error_rows=[]; grouped=[]; per_dim=[]
    for method in ['fixed','global','task','single']:
        for f in FRACTIONS:
            part=[r for r in errors if r['method']==method and r['fraction']==f]
            assert {r['state_id'] for r in part}=={s['id'] for s in states('validation')}
            for r in part:
                d=attempt/'errors'/'validation'/f'{method}_{f}'/f"state_{r['state_id']:03d}"
                assert verified(d)
                action=np.load(d/'action.npy',allow_pickle=False)
                reference=np.load(attempt/'features'/'validation'/f"state_{r['state_id']:03d}"/'action.npy',allow_pickle=False)
                assert action.shape==reference.shape==(32,14) and np.isfinite(action).all()
                delta=action.astype(np.float64)-reference.astype(np.float64)
                assert np.isclose(np.sqrt(np.mean(delta**2)),r['rmse'],rtol=2e-6,atol=1e-8)
                for dim in range(14):
                    per_dim.append(dict(method=method,fraction=f,state_id=r['state_id'],task_index=r['task_index'],
                        phase=r['phase'],dimension=dim,rmse=r['per_dimension_rmse'][dim],
                        mean_abs=r['per_dimension_mean_abs'][dim],max_abs=r['per_dimension_max_abs'][dim]))
                error_rows.append({k:v for k,v in r.items() if not k.startswith('per_dimension')})
            grouped.append(dict(method=method,fraction=f,group='all',group_value='all',**error_summary(part)))
            for field in ['task_index','phase']:
                for value in sorted({str(r[field]) for r in part}):
                    sub=[r for r in part if str(r[field])==value]
                    a=np.array([r['rmse'] for r in sub])
                    grouped.append(dict(method=method,fraction=f,group=field,group_value=value,
                        mean_rmse=float(a.mean()),p90_rmse=float(np.percentile(a,90)),max_rmse=float(a.max()),
                        max_abs=max(r['max_abs'] for r in sub)))
    csv_write(attempt/'error_summary.csv',grouped)
    csv_write(attempt/'numerical_checks.csv',error_rows)
    csv_write(attempt/'per_dimension_errors.csv',per_dim)
    all_raw=[]; all_coarse=[]; all_checks=[]; runtimes={}; summaries=[]
    splits=['validation']+(['test'] if candidate else [])
    for split in splits:
        methods=['eager_full','compile_graph_full']
        fractions=[25,50] if split=='validation' else [candidate['fraction']]
        methods += [f'compile_graph_{m}_{f}' for f in fractions for m in ['fixed','global']]
        gpu=set()
        for method in methods:
            stats,raw,coarse,checks,runtime=measured(attempt/'benchmarks'/split/method,split)
            gpu.add(runtime['gpu_inventory']);summaries.append(stats)
            all_raw+=raw;all_coarse+=coarse
            all_checks += [dict(split=split,method=method,**c) for c in checks]
            runtimes[f'{split}/{method}']=runtime
        assert len(gpu)==1,'Mixed allocation performance comparison'
    by={(r['split'],r['method']):r for r in summaries}
    for r in summaries:
        full=by[r['split'],'compile_graph_full']
        r['speedup_vs_strong']=full['wall_mean_ms']/r['wall_mean_ms']
        r['wall_reduction_pct']=100*(1-r['wall_mean_ms']/full['wall_mean_ms'])
    csv_write(attempt/'latency_results.csv',all_raw)
    csv_write(attempt/'action_latency_results.csv',all_coarse)
    csv_write(attempt/'summary.csv',summaries)
    dump(attempt/'execution_checks.json',all_checks)
    dump(attempt/'runtime_config.json',runtimes)
    stability=feature_report(attempt,plots)
    # Mask differences quantify whether one shared schedule resembles task-specific schedules.
    overlaps=[]
    for f in FRACTIONS:
        glob,_=load_schedule(attempt/'schedules'/f'global_{f}.json')
        g=np.asarray(glob)[1:]
        for task in range(12):
            for family in ['task','single']:
                m,_=load_schedule(attempt/'schedules'/f'{family}_{f}.json',task)
                a=np.asarray(m)[1:]
                overlaps.append(dict(fraction=f,task=task,family=family,
                    skip_jaccard=float(np.logical_and(g,a).sum()/max(np.logical_or(g,a).sum(),1)),
                    disagreement_fraction=float((g!=a).mean())))
    csv_write(attempt/'schedule_overlap.csv',overlaps)
    for family in ['fixed','global']:
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        for ax,f in zip(axes,FRACTIONS):
            m,_=load_schedule(attempt/'schedules'/f'{family}_{f}.json')
            ax.imshow(np.asarray(m).T,aspect='auto',origin='lower',vmin=0,vmax=1,cmap='Greys')
            ax.set(title=f'{family} {f}% eligible skip',xlabel='Denoising step',ylabel='Layer')
        fig.tight_layout();fig.savefig(plots/f'{family}_masks.png',dpi=160);plt.close(fig)
    figure,axes=plt.subplots(1,2,figsize=(11,4.5))
    for family in ['fixed','global','task','single']:
        rows=[r for r in grouped if r['method']==family and r['group']=='all']
        axes[0].plot([r['fraction'] for r in rows],[r['mean_rmse'] for r in rows],marker='o',label=family)
    axes[0].set(xlabel='Nominal eligible skip (%)',ylabel='Mean state action RMSE',title='Held-out validation, Eager')
    for family in ['fixed','global']:
        rows=[by['validation',f'compile_graph_{family}_{f}'] for f in [25,50]]
        axes[1].plot([r['wall_mean_ms'] for r in rows],[r['mean_rmse'] for r in rows],marker='o',label=family)
        for r in rows: axes[1].annotate(str(r['fraction'])+'%',(r['wall_mean_ms'],r['mean_rmse']))
    axes[1].set(xlabel='Full model wall mean (ms)',ylabel='Mean state action RMSE',title='Compile+Graph validation trade-off')
    for ax in axes: ax.legend();ax.grid(alpha=.25)
    figure.tight_layout();figure.savefig(plots/'error_latency.png',dpi=160);plt.close(figure)
    # Per-step/layer deviations include upstream error; do not label them causal local errors.
    layer_rows=[]
    for family in ['fixed','global']:
        for f in FRACTIONS:
            for s in states('validation'):
                path=attempt/'errors'/'validation'/f'{family}_{f}'/f"state_{s['id']:03d}"/'layer_deviations.csv'
                layer_rows += [dict(method=family,fraction=f,**r) for r in csv_read(path)]
    csv_write(attempt/'layer_deviations.csv',layer_rows)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for i,family in enumerate(['fixed','global']):
        for j,f in enumerate(FRACTIONS):
            rows=[r for r in layer_rows if r['method']==family and r['fraction']==f]
            values=np.array([float(r['output_rmse']) for r in rows]).reshape(36,10,30).mean(axis=0).T
            im=axes[i,j].imshow(values,aspect='auto',origin='lower'); fig.colorbar(im,ax=axes[i,j])
            axes[i,j].set(title=f'{family} {f}% output RMSE',xlabel='Step',ylabel='Layer')
    fig.tight_layout();fig.savefig(plots/'layer_output_deviation.png',dpi=160);plt.close(fig)
    test_result=None
    if candidate:
        f=candidate['fraction']
        test_result=gate(by['test',f'compile_graph_global_{f}'],by['test',f'compile_graph_fixed_{f}'],
            by['test',f'compile_graph_global_{f}']['wall_mean_ms'],by['test','compile_graph_full']['wall_mean_ms'])
        verdict='PASS: candidate meets the preregistered offline gates on held-out test' if test_result['passed'] else 'NO-GO: selected candidate did not retain all offline gains on held-out test'
    else:
        verdict='NO-GO for a universal candidate under the preregistered offline gates; test partition left unopened'
    task_better=[]
    for f in [25,50]:
        agg={r['method']:r for r in grouped if r['fraction']==f and r['group']=='all'}
        if agg['task']['mean_rmse']<agg['global']['mean_rmse']: task_better.append(f)
    report=['# FastWAM residual audit and whole-block ACS', '',f'**{verdict}.**','',
        'This is an offline feasibility/quality-proxy audit, not full BAC or a closed-loop success-rate claim. '
        'No training, BUA, submodule caching, new WAM, or simulator rollout was performed.', '',
        '## Protocol and data separation','',
        '12 tasks ×3 episodes ×3 temporal positions are available. Episode rank0 (36 states) is calibration; '
        'rank1 (36) is validation; rank2 (36) is final test only after candidate freezing. '
        'These are reused historical frozen inputs, not previously unseen data. Early/middle/late denote '
        'trajectory position, not contact/grasp labels. All original prompts/observations/proprio/noise are retained.', '',
        'All runs use BF16/H32/N10/shift5/30 layers with frozen source and checkpoint hashes. '
        'Cache is per action chunk; only the plan is shared across inputs. '
        'Whole-block means the complete attention/cross-attention/FFN layer residual; it is not BAC submodule granularity.', '',
        'ACS uses mean calibration cosine matrices and exact dynamic programming per layer. '
        'Each layer has exactly the same update count as Fixed. First step is full; '
        'all-skipped steps are repaired with minimum-score-loss within-layer swaps preserving budgets. '
        'Schedules were sealed before validation collection and are not fitted to validation/test features.', '',
        'Relative feature L1/L2 errors divide by target residual norm with floor1e-8. '
        'Both low-norm cosine vectors score1; one low-norm vector scores0. '
        'Absolute errors/norm ratios/low-norm markers are retained. Diagnostics are never timing evidence.', '',
        '## Eager validation action deviations','',
        '| Method | Eligible skip | Mean state RMSE | P90 state RMSE | Max state RMSE | Max abs |',
        '|---|---:|---:|---:|---:|---:|']
    for r in grouped:
        if r['group']=='all': report.append(f"| {r['method']} | {r['fraction']}% | {r['mean_rmse']:.6g} | {r['p90_rmse']:.6g} | {r['max_rmse']:.6g} | {r['max_abs']:.6g} |")
    report += ['', 'Global uses all36 calibration states; Task uses three per task; Single uses '
        'one early state per task. Task/Single plans require known task identity and are only numerical '
        'contrasts here, not compiled deployment candidates. 75% is diagnostic only.', '',
        f'Task-specific mean RMSE is lower than Global at these candidate budgets: {task_better}. '
        'This is a descriptive comparison, not proof that task-specific schedules meet the performance gates.', '',
        'Per-task and per-phase results, including regressions, are in [error_summary.csv](error_summary.csv); '
        '14-dimension errors are in [per_dimension_errors.csv](per_dimension_errors.csv). '
        'No action dimension is assigned a physical unit or semantic meaning without schema evidence.', '',
        '## Shared-profile evidence','',
        '![Calibration residual metrics](plots/residual_heatmap.png)', '',
        '![Profile variation](plots/profile_stability.png)', '',
        '[profile_stability.csv](profile_stability.csv) compares each layer/state temporal profile against '
        'Global and Task calibration profiles. [schedule_overlap.csv](schedule_overlap.csv) quantifies '
        'Global/Task/Single skip-mask overlap, excluding the common full first step. '
        'Only one calibration episode per task is available; these diagnostics cannot establish broad task-distribution generalization.', '',
        '![Fixed masks](plots/fixed_masks.png)', '', '![ACS masks](plots/global_masks.png)', '',
        '![Layer output deviation](plots/layer_output_deviation.png)', '',
        'Layer deviations compare the actual cached trajectory with the Full trajectory. They combine '
        'local residual mismatch and upstream error propagation; they do not identify a causal FFN error surge.', '',
        '## Same-allocation timing and execution checks','',
        '| Split | Method | Wall mean | Median | P90 | Action mean | vs strong Full | Mean RMSE |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        report.append(f"| {r['split']} | {r['method']} | {r['wall_mean_ms']:.3f} | {r['wall_median_ms']:.3f} | {r['wall_p90_ms']:.3f} | {r['action_mean_ms']:.3f} | {r['speedup_vs_strong']:.3f}× | {r['mean_rmse']:.6g} |")
    report += ['', 'Times are milliseconds. Each method has36 states ×5 timed repeats after3 warmups/state; '
        'Action elapsed uses2 separate coarse repeats. Wall covers full infer_action and CPU action return. '
        'Action includes scheduler and Graph live-input copies. VAE/text/video prefill are unchanged. '
        'No feature collector is active in measured processes. Setup/capture are excluded from latency.', '',
        'All compiled methods pass same-schedule Eager checks on all36 states, changed-noise and '
        'changed-observation checks; timed repeats equal their own warmup outputs. '
        'No recorded graph breaks or compiler counter changes occur during timing. '
        'The execution-equivalence gate max_abs≤0.25/RMSE≤0.02 is not a cached-vs-Full quality guarantee.', '',
        '![Error versus latency](plots/error_latency.png)', '',
        '## Candidate decision','',
        'Predeclared gate: mean action RMSE≤70% of same-budget Fixed, P90 RMSE≤Fixed, '
        'and model wall≤90% of same-allocation Compile+Graph Full. Selection uses compiled outputs '
        'paired to same-allocation Full Eager. Choose lowest wall, then lowest mean RMSE, then lower budget.', '',
        '| Budget | RMSE / Fixed | Wall reduction vs Full | RMSE gate | P90 gate | Speed gate | Pass |',
        '|---:|---:|---:|---|---|---|---|']
    for x in selection['comparisons']:
        c=x['checks']; report.append(f"| {x['fraction']}% | {x['rmse_ratio']:.4f} | {100*x['wall_reduction']:.2f}% | {c['mean_rmse_improves_30pct']} | {c['p90_rmse_not_worse']} | {c['wall_reduces_10pct']} | {x['passed']} |")
    report += ['', f'Frozen candidate: `{candidate}`.', '',f'Final test gate: `{test_result}`.', '',
        'No parameter or schedule is retuned from final test results. No-candidate is a completed '
        'negative finding, not a reason to silently implement BUA or substitute Task plans.', '',
        '## Setup and memory','',
        '| Split | Method | Setup/warmup s | Capture-setup s | Steady peak allocated GiB | Reserved GiB |',
        '|---|---|---:|---:|---:|---:|']
    for r in summaries:
        report.append(f"| {r['split']} | {r['method']} | {r['setup_warmup_seconds']:.2f} | {r['capture_setup_seconds']:.2f} | {r['peak_allocated_gib']:.3f} | {r['peak_reserved_gib']:.3f} |")
    report += ['', 'Capture-setup includes buffer cloning, stream warmup/compilation, synchronization and '
        'capture; it is not pure CUDA capture time. Compiler metrics overlap this timer. '
        'Full metrics and setup peaks are in [runtime_config.json](runtime_config.json). '
        'Sequential method processes and one allocation limit causal interpretation of small latency differences.', '',
        '## Artifacts and reproduction','',
        '- [summary.csv](summary.csv), [latency_results.csv](latency_results.csv), [action_latency_results.csv](action_latency_results.csv).',
        '- [numerical_checks.csv](numerical_checks.csv), [execution_checks.json](execution_checks.json), per-method saved actions.',
        '- [residual_metrics.csv](residual_metrics.csv), [layer_deviations.csv](layer_deviations.csv), profile and schedule diagnostics.',
        '- `features/` and `feature_index.json`: BF16 tensors, matrices and per-state checksummed receipts.',
        '- `schedules/`: complete masks, calibration IDs/hashes, repairs and sealed receipt.',
        '- `selection/candidate.json`: frozen decision and validation evidence.',
        '- `SPLITS.json`, `stage_status.json`, `VERIFICATION.json`: coverage, failures and provenance.', '',
        'Run from a correctly allocated H100 with the recorded image/AFS/environment: '
        '`bash worker.sh NEW_ATTEMPT`. Existing attempt names are rejected. '
        'For recovery, `bash worker.sh NEW_ATTEMPT --diagnostics-from /absolute/old/attempt` '
        'only imports checksummed compatible Full diagnostic states; all performance baselines and '
        'comparisons rerun on the new allocation. No automatic submission or retry is performed.', '',
        'CPU report regeneration: `python analyze.py --enable-residual-acs-audit --attempt-dir ATTEMPT --phase report`. '
        'The report is a whole-block ACS adaptation audit, not a reproduction claim for all BAC mechanisms.', '']
    (attempt/'REPORT.md').write_text('\n'.join(report))
    dump(attempt/'VERIFICATION.json',dict(identity=identity(),status='verified',
        validation_states=36,diagnostic_methods=12,diagnostic_action_pairs=432,
        measured_groups=len(summaries),wall_samples=len(all_raw),coarse_samples=len(all_coarse),
        candidate=candidate,test_result=test_result,test_opened=bool(candidate),
        decision=verdict,missing_required_methods=[]))
    print('REPORT_WRITTEN',attempt/'REPORT.md',verdict,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--enable-residual-acs-audit',action='store_true',required=True)
    p.add_argument('--attempt-dir',type=Path,required=True)
    p.add_argument('--phase',choices=['select','report'],required=True)
    a=p.parse_args()
    if a.phase=='select': select(a.attempt_dir)
    else: report(a.attempt_dir)


if __name__=='__main__': main()
