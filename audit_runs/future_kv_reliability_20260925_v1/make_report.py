"""Render the reviewed English report only after independent collection passes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
RAW=Path('/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    verified=json.loads((HERE/'COLLECTION_VERIFIED.json').read_text())
    assert verified['complete'] and verified['summary_sha256']==digest(RAW/'SUMMARY.json')
    summary=json.loads((RAW/'SUMMARY.json').read_text())
    inputs=json.loads((HERE/'frozen_v2/INPUTS.json').read_text())
    assert digest(HERE/'frozen_v2/INPUTS.json')==verified['inputs_sha256']
    assert verified['bundles']==1860 and verified['transitions']==372
    best=summary['best'];name=best['candidate']
    # The prose interpretation below is tied to the inspected actual result.
    assert name=='l19/V/relative_l2' and best['tasks_positive']==11
    def n(x):return 'NA' if x is None else f'{x:.6f}'
    stable=next(s for s in summary['stability'] if s['candidate']==name)
    seed_rows=[r for r in summary['table'] if r['candidate']==name]
    task_rows=[r for r in summary['per_task'] if r['candidate']==name and r['seed']=='mean4']
    reliable=summary['reliable']/summary['transitions'];stale=1-reliable
    k4=np.array([t['k4_rmse'] for t in inputs['transitions']])
    full=np.array([t['full16_rmse'] for t in inputs['transitions']])
    pair=[p['rho'] for p in stable['pairwise_seed_rho']]
    halves=[p['rho'] for p in stable['disjoint_pair_mean_rho']]
    loo=[p['rho'] for p in stable['seed_vs_other_three_rho']]
    primary=[r for r in summary['table'] if r['seed']=='mean4']
    top=[]
    for kind in ('K','V'):
        for metric in ('l2','relative_l2','cosine_distance'):
            rows=[r for r in primary if r['candidate'].split('/')[1:]==[kind,metric]]
            top.append(max(rows,key=lambda r:r['task_demeaned_rho_k4']))
    # Export every label with identities; never use offline replay actions as labels.
    with (HERE/'TRANSITIONS.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['suite','task','episode','transition_idx','previous_state','current_state',
                                   'K4_RMSE','full16_RMSE','reliable_lt_0p1','episode_success'])
        for t in inputs['transitions']:
            w.writerow([*t['key'],t['previous_state'],t['current_state'],t['k4_rmse'],t['full16_rmse'],
                        int(t['reliable']),t['episode_success']])
    lines=['# Future-KV reliability audit: final results','',
        '**Answer: yes, this frozen E16 cohort shows a substantial association with old-tail reliability.**',
        'The strongest exploratory signal is **layer 19 V relative L2** (zero-based layer index; the 20th block).',
        'Larger distance accompanies larger old-plan residual and a higher chance of a stale tail. The association',
        'survives task demeaning and is highly stable across the four tested noise seeds. It is **not yet a validated',
        'deployment gate**, a safety guarantee, or evidence that the noisy slot is a faithful future prediction.',
        '', '## Setting and verified coverage','',
        'Job `pt-c4qgw3xw` SUCCEEDED on 2026-09-25 at 15:41:43 +08:00; worker runtime 40 min 47 s, zero retries.',
        'One actual H100 80GB HBM3, PyTorch 2.7.1+cu128 / CUDA 12.8. Production BF16 compiled path;',
        '`emulate_precision_casts=False`. The approved mounts and job completion were checked using the cluster-operations workflow.',
        '',
        'Offline replay of the historical E16 Full-N10 cohort: **36 episodes, 12 tasks, four suites, 408 planning',
        'states and 372 adjacent E16 transitions**. All three failed episodes are retained; 36 terminal plans',
        'have no successor and are not transitions. These are not the newer September 25 sanity trajectories.',
        'Task/episode IDs are zero-based; each task uses three frozen initial states.',
        'H32 / N10 / shift5 / action seed42; same checkpoint and saved observation, instruction and proprioception.',
        'No environment rerun, classifier training, old extra-probe rerun or video decoding was performed.',
        '',
        'For each transition, save native future-slot1 KV at t and joint-path current-slot0 KV at t+16.',
        'Each three-slot prefill is `[current, noise1, noise2]`, first-frame-causal, with current timestep 0',
        'and future timestep 1000. Action-DiT reads current KV only. Four fixed CPU Gaussian seeds (71–74)',
        'control both future slots on each identical stored state. Current KV and action output are exactly',
        'unchanged across these seeds in the recorded checks. The next-current reference uses seed71.',
        '',
        'All 30 layers, K and V separately, retain 98 spatial tokens × 3072 channels. **1,860 full lossless BF16',
        'KV bundles** were archived (62.58 GiB tensor payload). Independent collection reread every bundle and',
        'recomputed all distances, original labels, 900 candidate/seed rows, and 10,800 per-task rows.',
        'Measured extraction cost: 1,524 joint prefills / 15,240 Action NFE; three warmup calls add 30 Action NFE.',
        'The offline actions are diagnostics only; labels remain attached to the original executed trajectories.',
        '', '## Labels and score convention','',
        '`K4 = RMSE(old[16:20], new[0:4])`; `full16 = RMSE(old[16:32], new[0:16])`,',
        'over all seven normalized action dimensions, using the unchanged original float32 definition.',
        f'**298 reliable / 74 stale**, with the strict threshold K4 < 0.1; prevalence {reliable:.4%} / {stale:.4%}.',
        '', '| Residual | Mean | Median | p90 | p95 |','|---|---:|---:|---:|---:|']
    for label,v in [('K4 RMSE',k4),('Full16 RMSE',full)]:
        lines.append(f'| {label} | {n(v.mean())} | {n(np.median(v))} | {n(np.quantile(v,.9))} | {n(np.quantile(v,.95))} |')
    lines += ['',
        'Flatten spatial tokens/channels within each layer: Euclidean L2 (not RMS), relative L2 with',
        '`max(||current_next||, 1e-12)` as denominator, and `1 - cosine(future,current_next)`.',
        'Compute in float64 from the stored BF16 tensors. Mean4 averages four scalar distances, not KV.',
        'Task demeaning subtracts raw within-task means before ranking. For reliable classification use',
        '`score=-distance`; for stale use `score=+distance`. AP is tie-aware average precision.',
        '', '## Main result','',
        '| Signal | K4 rho | Task-demeaned K4 rho | Full16 rho | Reliable AUROC | Reliable AP |',
        '|---|---:|---:|---:|---:|---:|']
    for r in top:
        lines.append(f"| {r['candidate']} | {n(r['rho_k4'])} | {n(r['task_demeaned_rho_k4'])} | {n(r['rho_full16'])} | {n(r['reliable_auroc'])} | {n(r['reliable_ap'])} |")
    lines += ['',
        'The table shows the best layer within each K/V–metric family under the predeclared mean4',
        'task-demeaned K4-rho ordering. The overall winner is selected from **180 candidates** in-sample;',
        'it is not a held-out performance estimate. No seed or score-sign selection was used.',
        f"For the winner, task-demeaned full16 rho = **{n(best['task_demeaned_rho_full16'])}**; stale AUROC = **{n(best['stale_auroc'])}**",
        f"and stale AP = **{n(best['stale_ap'])}**. AP reference prevalences are {reliable:.6f} (reliable) and {stale:.6f} (stale).",
        '', '## Per-task consistency of the winner','',
        '**11/12 positive**, one negative, no undefined K4 correlations. The negative task is Goal/task2,',
        'which has no stale transitions. Single-class AUROC/AP are reported as NA, not fabricated.',
        '', '| Task | Transitions | Stale | K4 rho | Reliable AUROC | Reliable AP |',
        '|---|---:|---:|---:|---:|---:|']
    for r in task_rows:
        lines.append(f"| {r['task']} | {r['n']} | {r['stale']} | {n(r['rho_k4'])} | {n(r['reliable_auroc'])} | {n(r['reliable_ap'])} |")
    lines += ['',
        'Task effects remain heterogeneous; several tasks have only one or two stale examples.',
        'Long contributes 197/372 transitions, so pooled statistics are not an equally weighted task average.',
        '', '## Noise-seed stability','',
        '| Future seed | K4 rho | Task-demeaned rho | Reliable AUROC | Reliable AP |',
        '|---|---:|---:|---:|---:|']
    for r in seed_rows:
        lines.append(f"| {r['seed']} | {n(r['rho_k4'])} | {n(r['task_demeaned_rho_k4'])} | {n(r['reliable_auroc'])} | {n(r['reliable_ap'])} |")
    lines += ['',
        '**The winning score is stable across the tested seeds.** The same layer/K-or-V/metric wins under',
        'the declared ordering for each individual seed as well as mean4. For this fixed candidate:',
        '',
        f"- Per-transition score standard deviation: median {n(stable['score_std_median'])}, p95 {n(stable['score_std_p95'])}.",
        f"- Relative standard deviation: median {stable['relative_std_median']:.4%}, p95 {stable['relative_std_p95']:.4%}.",
        f'- Pairwise individual-seed score-ranking rho: **{min(pair):.6f}–{max(pair):.6f}**.',
        f'- Disjoint two-seed averages: **{min(halves):.6f}–{max(halves):.6f}** across all three partitions.',
        f'- Each seed vs the mean of the other three: {min(loo):.6f}–{max(loo):.6f}.',
        '',
        '**Averaging modestly improves ranking stability, but does not clearly improve predictive performance.**',
        'Disjoint-half means agree more closely than individual seeds. Mean4 rho/AUROC remain within the',
        'single-seed range; seed73 alone is slightly higher on both metrics. Four seeds do not justify a',
        'universal averaging or deployment claim.',
        '',
        'Stability is not uniform across every layer: layer0/V/cosine has a worst pairwise seed rho of',
        '-0.551561 and weak mean4 residual association. Across the 180 candidates, the median of the',
        'worst-pair rho is 0.992350; for disjoint-half means it is 0.996497. Absolute perturbations and',
        'ranking stability are different concepts; the winner is stable, but not every noisy representation is.',
        '', '## Interpretation and limits','',
        'The data support a useful **observational reliability signal at t+16**: agreement with the earlier',
        'future-slot representation predicts agreement between the remaining old action tail and a fresh plan.',
        'Task demeaning, positive within-task directions and seed stability strengthen that interpretation.',
        '',
        'They do not establish held-out calibration, a deployment threshold, actual success when executing',
        'the old tail, or improved SR/speed. Transitions are dependent within 36 episodes, and the winner',
        'was selected on the same data. No classifier or closed-loop reuse intervention was tested.',
        'No wrong-pair or fresh-current-drift control was run in this audit, so the association is not shown',
        'to be specific to a predicted future rather than generic state/conditioning change.',
        '',
        'Future1 is a noisy sigma1 representation; current-next is a clean current slot. K also retains',
        'different native temporal RoPE positions (1 vs 0). Both K and V may encode changing proprioception',
        'and context through later layers. Therefore this is not a pure visual prediction-error measurement.',
        'The score requires the realized observation at t+16 and cannot be used at t before that observation.',
        '', '## Artifacts and completion evidence','',
        '- [All 180 mean4 layer/K/V/metric rows](ALL_LAYERS.md), including full16, task signs and both classes.',
        '- [All 372 original residual labels and identities](TRANSITIONS.csv).',
        f'- [All 900 seed/mean4 metric rows]({RAW}/metrics.csv) and [all 10,800 per-task rows]({RAW}/per_task.csv).',
        f'- [Seed stability and full summary]({RAW}/SUMMARY.json); [per-transition scores]({RAW}/scores.npz).',
        '- [Independent verification](COLLECTION_VERIFIED.json), [recheck implementation](recheck.py), and [protocol](PROTOCOL.md).',
        f'- [Raw tensor inventory]({RAW}/EXTRACTION_COMPLETE.json) points to all full BF16 K/V bundles.',
        f"- Raw summary SHA256: `{digest(RAW/'SUMMARY.json')}`.",
        '',
        'The runtime harness SHA `f893192e...` hashes the MANIFEST.json file; `cd3b91a9...` hashes its',
        'listed file content. Both were verified; the different hash values are not source drift.',
        'Worker completion markers retain `scientific_review_complete=false`; this final report and the',
        'local completion audit supply the interpretation without modifying immutable raw artifacts.',
        '', '**Audit complete. No classifier training or new GPU submission is authorized or performed by this report.**']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    appendix=['# All layer-wise results (mean4)','',
        'Layers are zero-based. No spatial pooling. All 180 candidates are shown, not only the winner.',
        'Mean4 averages four scalar distances; reliable score=-distance, stale score=+distance.',
        'AUROC is the same under simultaneous score/label reversal; the two AP values differ.',
        'Signs count within-task K4 rho as positive/negative/zero/undefined. All statistics are descriptive.',
        '', '| Candidate | K4 rho | Demeaned K4 rho | Full16 rho | Demeaned full16 rho | AUROC (both classes) | Reliable AP | Stale AP | Task signs +/−/0/NA |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in primary:
        appendix.append(f"| {r['candidate']} | {n(r['rho_k4'])} | {n(r['task_demeaned_rho_k4'])} | {n(r['rho_full16'])} | {n(r['task_demeaned_rho_full16'])} | {n(r['reliable_auroc'])} | {n(r['reliable_ap'])} | {n(r['stale_ap'])} | {r['tasks_positive']}/{r['tasks_negative']}/{r['tasks_zero']}/{r['tasks_undefined']} |")
    (HERE/'ALL_LAYERS.md').write_text('\n'.join(appendix)+'\n')
    print('REPORTS_WRITTEN',name)


if __name__=='__main__':main()
