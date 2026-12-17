"""Within-layer stability, prespecified descriptive groups, and report artifacts."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from common import read, save, sha


def correlation(a, b):
    x, y = rankdata(a), rankdata(b)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def distribution(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    return dict(n=len(x), median=float(np.median(x)) if len(x) else None,
                p10=float(np.quantile(x, .1)) if len(x) else None,
                p90=float(np.quantile(x, .9)) if len(x) else None)


def variation(x):
    # x = conditions, layers, heads, descriptors. Do not conflate layer effects with heads.
    inter = x.mean(0).var(axis=1).mean(0)
    intra = x.var(axis=0).mean(axis=(0, 1))
    return dict(intra=intra.tolist(), inter_within_layer=inter.tolist(),
                intra_over_inter=[float(a/b) if b > 1e-12 else None for a, b in zip(intra, inter)],
                inter_all_layer_heads=x.mean(0).reshape(-1, x.shape[-1]).var(0).tolist())


def stability(x, states, names):
    # x = states, steps, layers, heads, features (action queries averaged equally).
    grouped = {}
    for label, keyfunc in [('task', lambda s: tuple(s['key'][:2])),
                           ('episode', lambda s: tuple(s['key'][:3]))]:
        keys = sorted({keyfunc(s) for s in states})
        grouped[label] = np.stack([x[[i for i,s in enumerate(states) if keyfunc(s)==k]].mean((0,1)) for k in keys])
    grouped['planning_state'] = x.mean(1)
    grouped['denoising_step'] = x.mean(0)
    grouped['state_step'] = x.reshape(-1, *x.shape[2:])
    out = {}
    for axis, values in grouped.items():
        ref = values.mean(0)
        ranks = {}
        for f in [names.index(n) for n in ('video_mass', 'camera0_fraction', 'video_entropy')]:
            # Compare every condition to a leave-one-condition-out reference.
            rs = [correlation(values[i,l,:,f], (ref[l,:,f]*len(values)-values[i,l,:,f])/(len(values)-1))
                  for i in range(len(values)) for l in range(values.shape[1])]
            ranks[names[f]] = distribution(rs)
        out[axis] = dict(conditions=len(values), **variation(values), rank_stability=ranks)
    return out


def candidates(x, states, names):
    discovery = x[[i for i,s in enumerate(states) if s['phase']=='discovery']]
    validation = x[[i for i,s in enumerate(states) if s['phase']=='validation']]
    chosen, considered = [], []
    # At most three high/low pairs; selection on episode0 only, verification on episodes1/2.
    for name in ('video_mass', 'camera0_fraction', 'video_entropy'):
        f = names.index(name)
        d = discovery[...,f].reshape(-1, *x.shape[2:4])
        v = validation[...,f].reshape(-1, *x.shape[2:4])
        mean = d.mean(0)
        possibilities = []
        for layer in range(mean.shape[0]):
            inter = mean[layer].var()
            ratio = d[:,layer].var(0).mean() / max(inter, 1e-12)
            low, high = int(mean[layer].argmin()), int(mean[layer].argmax())
            ranks = rankdata(d[:,layer], axis=1) / mean.shape[1]
            rate = min(float((ranks[:,low] <= .25).mean()), float((ranks[:,high] >= .75).mean()))
            gap = float(mean[layer,high]-mean[layer,low])
            if ratio <= .25 and rate >= .8 and gap >= .15:
                possibilities.append((gap, layer, low, high, float(ratio), rate))
        if not possibilities:
            considered.append(dict(feature=name, discovery_gate=False))
            continue
        gap, layer, low, high, ratio, rate = max(possibilities)
        ranks = rankdata(v[:,layer], axis=1) / mean.shape[1]
        vrate = min(float((ranks[:,low] <= .25).mean()), float((ranks[:,high] >= .75).mean()))
        vratio = float(v[:,layer].var(0).mean() / max(v[:,layer].mean(0).var(), 1e-12))
        vgap = float(v[:,layer,high].mean()-v[:,layer,low].mean())
        passed = vrate >= .8 and vratio <= .25 and vgap >= .15
        row = dict(feature=name, discovery_gate=True, layer=layer, low=low, high=high,
                   discovery_gap=gap, discovery_ratio=ratio, discovery_rank_rate=rate,
                   validation_gap=vgap, validation_ratio=vratio, validation_rank_rate=vrate, validation_gate=passed)
        considered.append(row)
        if passed:
            for head, polarity in [(low,'low'),(high,'high')]:
                if not any(c['layer']==layer and c['head']==head for c in chosen):
                    chosen.append(dict(layer=layer, head=head, feature=name, polarity=polarity))
    return dict(rule='Episode0 select highest-gap within-layer pair per feature: gap>=.15, intra/inter<=.25, quartile retention>=.8; same gates in episodes1/2; exploratory thresholds, not significance tests',
                considered=considered, selected=chosen)


def analyze(root):
    inventory = read(root/'PROFILE_COMPLETE.json')
    cat = read(root/'INPUTS.json')
    states = cat['states']
    assert len(inventory['states']) == len(states)
    values, position, spatial, numerics = [], [], [], []
    names = None
    for state, row in zip(states, inventory['states']):
        assert row['id'] == state['id'] and sha(root/row['file']) == row['sha256']
        with np.load(root/row['file'], allow_pickle=False) as data:
            a = data['descriptors']
            names_now = data['names'].tolist()
            if names is None: names=names_now
            assert names_now == names and np.isfinite(a).all()
            assert a.shape[:2] == (10, inventory['layers']) and a.shape[2:4] == (inventory['heads'],32)
            assert np.allclose(a[...,0]+a[...,1],1,atol=1e-5)
            values.append(a.mean(3))
            position.append(a.mean(0))
            spatial.append(data['maps'].mean(0))
        numerics.append(row['numerics'])
    x = np.stack(values)
    np.savez_compressed(root/'HEAD_DESCRIPTORS.npz', mean=x.mean((0,1)), std=x.std((0,1)),
        by_step=x.mean(0), by_position=np.mean(position,axis=0), spatial=np.mean(spatial,axis=0), names=names)
    result = dict(names=names, axes=['state','step','layer','head','feature'], stability=stability(x,states,names),
                  max_numerics={k:max(r[k] for r in numerics) for k in numerics[0]})
    save(root/'STABILITY.json',result)
    selected = candidates(x,states,names)
    save(root/'SELECTION.json',selected)
    # Every head's descriptor is machine readable and sortable without clustering choices.
    import csv
    with (root/'heads.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['layer','head',*names])
        avg=x.mean((0,1))
        for l,h in np.ndindex(avg.shape[:2]): w.writerow([l,h,*avg[l,h].tolist()])
    return selected


def report(root):
    stats, selection = read(root/'STABILITY.json'), read(root/'SELECTION.json')
    runtime = read(root/'runtime.json')
    interventions = read(root/'INTERVENTIONS.json')
    lines = ['# Action–Video head functional audit', '',
        f"Runtime: {runtime['layers']} layers, {runtime['heads']} heads/layer, head dimension {runtime['head_dim']}; Action hidden dimension {runtime['action_hidden_dim']}. H32, N10; 108 states, 12 tasks, 36 episodes.", '',
        'The isolated eager diagnostic records post-normalization/post-RoPE Q and concatenated current-video/action K, recomputes FP32 softmax(QKᵀ/√d) with the production mask, and returns the original SDPA output. No production source or compiled graph is edited. Camera regions refer to token locations; receptive fields may cross camera seams. Text/proprio cross-attention is outside this audit.', '',
        'Numerical controls (normalized action units):', '```json', __import__('json').dumps(stats['max_numerics'],indent=2),'```','',
        'Within-layer intra/inter variance ratios and leave-one-condition-out head rank correlations:', '',
        '| Axis | video mass ratio | camera fraction ratio | video entropy ratio | video rank median |',
        '|---|---:|---:|---:|---:|']
    for axis,r in stats['stability'].items():
        vals=[r['intra_over_inter'][stats['names'].index(n)] for n in ('video_mass','camera0_fraction','video_entropy')]
        lines.append('| '+axis+' | '+' | '.join('undefined' if v is None else f'{v:.3g}' for v in vals)+' | '+str(r['rank_stability']['video_mass']['median'])+' |')
    lines += ['', 'Selection and held-out episode confirmation:', '```json', __import__('json').dumps(selection,indent=2), '```', '',
              'Intervention summary is in INTERVENTIONS.json: per-state full H32 RMSE, max absolute difference, first-4 RMSE; eager and compiled comparators; selected-head sham numerical controls. All intervention keys retain action KV.', '',
              'Attention stability alone does not establish function. Review intervention effects against sham and eager/compiled drift, cross-task consistency, and high/low pair differences before assigning the final YES / PARTIAL / NO verdict.', '',
              '**Verdict: pending scientific review of actual intervention evidence.** No pruning recommendation.', '',
              'Limits: 12 development tasks, three saved states per episode, one saved action noise per state; no closed-loop causal success claim. States and steps are repeated measures, not independent trials. Zero camera/video mass gives zero conditional descriptors; unconditional masses must be consulted.']
    (root/'REPORT_DRAFT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    analyze(a.output)
    if (a.output/'INTERVENTIONS.json').exists(): report(a.output)
