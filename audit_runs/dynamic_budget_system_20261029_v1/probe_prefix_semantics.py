"""Exploratory train/validation readouts; no test access or frozen-run mutations.

Labels describe measured joints and the Full policy's predicted action motion.
They do NOT label contact, successful grasp, uncertainty, or recovery.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / 'control_feature_budget_20261027_v1'
sys.path.insert(0, str(PILOT))
from representations import load_arrays, load_rep, ridge_fit, ridge_predict, site_tokens


def scores(y, pred):
    den = ((y - y.mean(0)) ** 2).sum(0)
    return np.where(den > 1e-10, 1 - ((pred-y)**2).sum(0) / np.maximum(den, 1e-10), np.nan)


def fit_readout(x, y, tr, va):
    # Fixed alpha: do not select a readout separately on each validation label.
    model = ridge_fit(x[tr], y[tr], 10.)
    return scores(y[va], ridge_predict(model, x[va])).tolist()


def fit_gain(x, gain, tr, va):
    model = ridge_fit(x[tr], gain[tr], 10.)
    pred = ridge_predict(model, x[va])
    return dict(validation_r2=scores(gain[va], pred).tolist(),
                validation_spearman=[float(spearmanr(gain[va, j], pred[:, j]).statistic)
                                     for j in range(gain.shape[1])])


def main():
    torch.set_num_threads(4)
    rows, a = load_arrays('development')
    tr = np.array([i for i, r in enumerate(rows) if r['split'] == 'train'])
    va = np.array([i for i, r in enumerate(rows) if r['split'] == 'validation'])
    assert not {rows[i]['episode_index'] for i in tr} & {rows[i]['episode_index'] for i in va}
    prop = []
    for row in rows:
        with np.load(row['file']) as obs:
            prop.append(obs['proprio'].reshape(14))
    prop = np.stack(prop)
    full = a['actions'][:, 0, :8].astype(np.float64)
    joints = [i for i in range(14) if i not in (6, 13)]
    labels = ['current_left_gripper', 'current_right_gripper',
              'full_left_gripper_range8', 'full_right_gripper_range8',
              'full_joint_motion_rms8']
    y = np.column_stack([prop[:, 6], prop[:, 13], np.ptp(full[:, :, 6], axis=1),
                         np.ptp(full[:, :, 13], axis=1),
                         np.sqrt(np.mean(np.diff(full[:, :, joints], axis=1)**2, axis=(1, 2)))])
    err = np.sqrt(np.mean((a['actions'][:, :, :8].astype(float) - full[:, None])**2, axis=(2, 3)))
    gain = np.column_stack([err[:, 2], err[:, 2]-err[:, 1]])
    out = dict(exploratory=True, test_accessed=False, labels=labels,
               train_states=len(tr), validation_states=len(va), ridge_alpha=10.,
               label_scope='Normalized coordinates; future labels from offline Full policy, not successful control ground truth.',
               selection_scope='Individual BSF groups ranked on validation below. Their scores are exploratory selection scores, not independent evaluation.',
               source_manifest_sha256=hashlib.sha256((PILOT/'MANIFEST.json').read_bytes()).hexdigest(),
               baselines={}, sites={})
    out['gain_labels'] = ['rmse50_equals_gain50_to_full', 'rmse50_minus_rmse25']
    out['gain_baselines'] = {name:fit_gain(x, gain, tr, va) for name,x in [('proprio',prop),('probe19',a['probe19'])]}
    out['offline_semantic_gain_correlations'] = {
        name:[float(spearmanr(y[va,j], gain[va,k]).statistic) for k in range(2)]
        for j,name in enumerate(labels)}
    out['offline_semantic_gain_note'] = 'Full-derived labels are diagnostic ONLY; future Full actions cannot be used as router inputs.'
    out['baselines']['proprio'] = fit_readout(prop, y, tr, va)
    out['baselines']['probe19'] = fit_readout(a['probe19'], y, tr, va)
    semantic_predictions = {}
    for site in ('prefix_l2', 'prefix_l14', 'prefix_l29'):
        x = torch.as_tensor(site_tokens(a, site), dtype=torch.float32)
        result = {}
        for kind in ('pca', 'sae', 'bsf'):
            rep = load_rep(site, kind, 'cpu')
            z = rep.codes(x).numpy()
            pooled = np.concatenate([z.mean(1), z.std(1)], axis=1)
            model = ridge_fit(pooled[tr], y[tr], 10.)
            semantic_predictions[site, kind] = ridge_predict(model, pooled[va])
            result[kind] = dict(all_codes_r2=fit_readout(pooled, y, tr, va))
            result[kind]['direct_gain_readout'] = fit_gain(pooled, gain, tr, va)
            if kind == 'bsf':
                grouped = z.reshape(len(rows), z.shape[1], 32, 3)
                groups = []
                for g in range(32):
                    f = np.concatenate([grouped[:, :, g].mean(1), grouped[:, :, g].std(1)], axis=1)
                    groups.append(dict(group=g, validation_r2=fit_readout(f, y, tr, va)))
                result[kind]['groups'] = groups
                result[kind]['top_group_by_label'] = [
                    max(groups, key=lambda v: v['validation_r2'][j]) for j in range(len(labels))]
        out['sites'][site] = result
        print('PREFIX_READOUT_DONE', site, flush=True)
    scale = np.maximum(y[tr].std(0), 1e-8)
    out['cross_layer_disagreement'] = {}
    for kind in ('pca', 'sae', 'bsf'):
        for early, late in [('prefix_l2','prefix_l14'), ('prefix_l14','prefix_l29')]:
            d = (semantic_predictions[early,kind]-semantic_predictions[late,kind])/scale
            # Only predicted future control variables, with normalization from train.
            score = np.mean(d[:,2:]**2, axis=1)
            out['cross_layer_disagreement'][kind+'_'+early+'_'+late] = dict(
                gain_spearman=[float(spearmanr(score, gain[va,k]).statistic) for k in range(2)],
                definition='Mean squared site disagreement in predicted gripper range and joint motion, scaled by train target std; not calibrated uncertainty.')
    path = HERE/'PREFIX_SEMANTIC_READOUT.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(baselines=out['baselines'], sites={s:{k:v['all_codes_r2'] for k,v in d.items()} for s,d in out['sites'].items()})))


if __name__ == '__main__':
    main()
