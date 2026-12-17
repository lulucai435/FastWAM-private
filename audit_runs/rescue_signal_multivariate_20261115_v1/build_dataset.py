"""Frozen CPU features from observed video/action reads; no new model calls."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
VIDEO = ROOT.parent / 'rescue_signal_video_qkv_20261114_v1'
ACTION = ROOT.parent / 'rescue_signal_video_action_20261114_v1'
EPS = 1e-12
BANDS = ((0, 10), (10, 20), (20, 30))
PAIRED_BANDS = ((0, 10), (10, 20), (20, 29))


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pool(x, bands=BANDS):
    return np.stack([x[a:b].mean(0) for a, b in bands])


def routing_mi(weights):
    """Discrete I(reader;location) induced by attention, in nats.

Each [reader,location] nonnegative matrix is globally normalized. Reader
marginals therefore retain differing actual world mass. This is a routing
statistic within one state, not MI of latent Q and K random variables.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 3 or w.min() < 0 or not np.isfinite(w).all():
        raise ValueError('Expected finite nonnegative [layer,reader,location]')
    mass = w.sum((1, 2))
    if np.any(mass <= EPS): raise ValueError('No world mass for routing MI')
    p = w / mass[:, None, None]
    independent = p.sum(2, keepdims=True) * p.sum(1, keepdims=True)
    term = np.zeros_like(p)
    active = p > 0
    term[active] = p[active] * np.log(p[active] / independent[active])
    mi = term.sum((1, 2))
    if mi.min() < -1e-10: raise ValueError('Negative mutual information')
    return np.maximum(mi, 0.)


def load_features(root, sid, pins):
    folder = root / 'features' / sid
    receipt = read(folder / 'COMPLETE.json')
    for file, key in [('FEATURES.npz', 'features_sha256'), ('METADATA.json', 'metadata_sha256')]:
        path = folder / file
        assert sha(path) == receipt[key], path
        pins[str(path)] = sha(path)
    pins[str(folder / 'COMPLETE.json')] = sha(folder / 'COMPLETE.json')
    with np.load(folder / 'FEATURES.npz', allow_pickle=False) as z:
        return {k: np.asarray(z[k], dtype=np.float64) for k in z.files}


def names_banded(prefix, count):
    return [f'{prefix}.band{band}.{j}' for band in range(3) for j in range(count)]


def main():
    labels = read(ACTION / 'LABELS.json')['rows']
    states = {s['state_id']: s for s in read(ACTION / 'STATES.json')['rows']}
    pins = {str(p): sha(p) for p in [ACTION / 'LABELS.json', ACTION / 'STATES.json',
                                      ACTION / 'MANIFEST.json', VIDEO / 'MANIFEST.json']}
    tasks = sorted({s['task'] for s in labels})
    camera = [np.arange(80), np.array([y*10+x for y in range(8,12) for x in range(5)]),
              np.array([y*10+x for y in range(8,12) for x in range(5,10)])]
    phase_names = ['phase.first_plan', 'phase.log1p_plan']
    history_phase_names = ['phase.log1p_plan', 'phase.previous_budget_div165']
    video_names = [f'video.{k}.band{b}' for k in ('entropy','dispersion','q_rms','k_rms','v_rms') for b in range(3)]
    mi_names = [f'routing_mi.{reader}_{loc}.band{b}' for reader in ('query','head')
                for loc in ('token','camera') for b in range(3)]
    head_names = [f'action_read.camera_mass.band{b}.head{h}.camera{c}' for b in range(3) for h in range(24) for c in range(3)]
    head_names += [f'action_read.conditional_entropy.band{b}.head{h}' for b in range(3) for h in range(24)]
    history_names = [f'history.{k}.band{b}' for k in ('q_novelty','k_novelty','v_novelty','attention_js',
                     'routing_mismatch','content_mismatch','joint_mismatch') for b in range(3)]
    interaction_names = [f'interaction.{kind}.band{b}.head{h}.camera{c}' for kind in ('joint','content','direct_v_novelty')
                         for b in range(3) for h in range(24) for c in range(3)]
    specifications = {
        'phase': ('all', phase_names, [0,1]),
        'task_phase': ('all', phase_names + ['task.'+t for t in tasks], list(range(2+len(tasks)))),
        'video_static': ('all', phase_names + video_names, [0,1]),
        'routing_mi': ('all', phase_names + mi_names, [0,1]),
        'world_action_heads': ('all', phase_names + video_names + head_names + mi_names, [0,1]),
        'history_phase': ('history', history_phase_names, [0,1]),
        'history_video': ('history', history_phase_names + history_names, [0,1]),
        'history_world_action': ('history', history_phase_names + history_names + interaction_names + mi_names, [0,1]),
    }
    matrices = {k: [] for k in specifications}
    rows, mi_layers = [], []
    for label in labels:
        sid = label['state_id']; state = states[sid]
        history = state['previous'] is not None
        v = load_features(VIDEO, sid, pins); a = load_features(ACTION, sid, pins)
        assert a['world_weights_by_head'].shape == (30,24,120)
        assert a['world_weights_by_query'].shape == (30,8,120)
        assert np.allclose(a['world_weights_by_head'].mean(1), a['action_world_weight_patch'], atol=2e-6)
        phase = np.array([label['index']==0, np.log1p(label['index'])], dtype=float)
        vglobal = np.concatenate([pool(v['current_entropy_patch'].mean(1)), pool(v['current_dispersion_patch'].mean(1))] +
                        [pool(np.sqrt((v['current_qkv_rms_patch'][k]**2).mean(1))) for k in range(3)])
        mi = []
        for reader in ('query', 'head'):
            weight = a['world_weights_by_'+reader]
            cams = np.stack([weight[:,:,idx].sum(-1) for idx in camera], axis=-1)
            mi.extend([routing_mi(weight), routing_mi(cams)])
        mi_layers.append(np.stack(mi))
        mi_bands = np.concatenate([pool(x) for x in mi])
        head_cam = np.stack([a['world_weights_by_head'][:,:,idx].sum(-1) for idx in camera], axis=-1)
        head_vec = np.r_[pool(head_cam).ravel(), pool(a['world_conditional_entropy'].mean(-1)).ravel()]
        values = {
            'phase': phase,
            'task_phase': np.r_[phase, [float(label['task']==t) for t in tasks]],
            'video_static': np.r_[phase, vglobal],
            'routing_mi': np.r_[phase, mi_bands],
            'world_action_heads': np.r_[phase, vglobal, head_vec, mi_bands],
        }
        if history:
            history_phase = np.array([np.log1p(label['index']), state['previous_budget']/165.])
            history_global = v['history_band'].ravel()
            weighted = a['world_weights_by_head'][1:30]
            denom = np.sqrt(v['current_value_mse_patch'][:29].mean(-1))
            if np.any(denom <= EPS): raise ValueError('Current V normalization degenerate')
            interactions=[]
            for kind in ('joint','content','direct_v_novelty'):
                linear = kind == 'direct_v_novelty'
                change = v['history_v_novelty_patch'][1:30] if linear else v['history_'+kind+'_delta_mse_patch'][:29]
                spatial = np.stack([(weighted[:,:,idx] * change[:,None,idx]).sum(-1) for idx in camera], axis=-1)
                if not linear: spatial = np.sqrt(np.maximum(spatial,0)) / denom[:,None,None]
                interactions.append(pool(spatial, PAIRED_BANDS).ravel())
            values.update(history_phase=history_phase, history_video=np.r_[history_phase, history_global],
                          history_world_action=np.concatenate([history_phase, history_global] + interactions + [mi_bands]))
        for name, (cohort,names,nuisance) in specifications.items():
            x = values[name] if name in values else np.full(len(names), np.nan)
            assert x.shape == (len(names),), (name, x.shape, len(names))
            if cohort=='all' or history: assert np.isfinite(x).all(), name
            matrices[name].append(x)
        rows.append({**{k:label[k] for k in ('state_id','task','scene','group','index','delta_sr')},
                     'history_valid':history, 'history_available':history,
                     'previous_budget':state['previous_budget'] if history else None})
    np.savez_compressed(ROOT/'DATASET.npz', **{k:np.stack(v) for k,v in matrices.items()}, routing_mi_layers=np.stack(mi_layers))
    metadata = dict(rows=rows, families={k:dict(array_key=k,cohort=c,feature_names=n,nuisance_columns=z)
                     for k,(c,n,z) in specifications.items()},
        definitions=dict(routing_mi='I(query or head; world token or camera) from normalized attention mass, in nats; not MI(Q;K)',
            feature_label_mi='Separate downstream empirical MI between discretized readouts and benefit label',
            static_bands=BANDS,interaction_bands=PAIRED_BANDS,
            interaction='Video joint/content l paired action l+1; direct V novelty same layer; all fixed heads and cameras retained',
            raw_qkv_available=False,
            forbidden_features=['controlled history','mean-position-template computed with all states','completed action suffix','outcome file contents beyond target/group']),
        caveats=['Labels previously examined during signal development; grouped CV remains exploratory',
                 '32 history states have only2rescues in2groups; no independent validation claim',
                 'First-plan history is absent, never zero-filled; static and history cohorts analyzed separately'])
    (ROOT/'DATASET.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'SOURCE_INPUTS.json').write_text(json.dumps(dict(files=pins),indent=2)+'\n')
    print(json.dumps({k:np.stack(v).shape for k,v in matrices.items()}))


if __name__=='__main__': main()
