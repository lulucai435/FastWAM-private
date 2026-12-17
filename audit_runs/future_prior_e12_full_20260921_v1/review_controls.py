"""Supplemental descriptive controls and fixed-dataset provenance; no GPU calls."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from recheck_results import classification, correlation

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/ckpt/FastWAM/audits/20260921_future_prior_e12_full_v1')
OLD = Path('/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1')
summary = json.loads((ROOT / 'analysis/summary.json').read_text())
old_review = json.loads((HERE.parent / 'future_prior_e16_full_20260919_v1/RESULT_RECHECK.json').read_text())

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

for relative, expected in old_review['artifacts'].items():
    assert digest(OLD / relative) == expected, relative
assert digest(HERE.parent / 'future_prior_e16_full_20260919_v1/RESULTS.md') == '5ca85e46ffa7bc58711e22f68691508e1c089733a6a98dde3ab224ff44d10222'
old_eps = {}
for path in (OLD / 'collection/future_prior_e16').glob('*/task*/episode*/episode.json'):
    row = json.loads(path.read_text())
    old_eps[row['suite'], row['task'], row['episode']] = row
assert len(old_eps) == 36
for row in summary['episode_inventory']:
    key = row['suite'], row['task'], row['episode']
    assert row['initial_state'] == old_eps[key]['initial_state']
    assert row['instruction'] == old_eps[key]['instruction']

with (ROOT / 'analysis/transitions_mean4.csv').open() as stream:
    rows = list(csv.DictReader(stream))
with (ROOT / 'residuals/transitions_by_seed.csv').open() as stream:
    seed_rows = list(csv.DictReader(stream))
def identity(row):
    return row['suite'], int(row['task']), int(row['episode']), int(row['transition_idx'])
seed_groups = {}
for row in seed_rows:
    seed_groups.setdefault(identity(row), []).append(row)
assert len(seed_groups) == len(rows) == 436
for row in rows:
    members = sorted(seed_groups.pop(identity(row)), key=lambda r: int(r['probe_seed']))
    assert [int(r['probe_seed']) for r in members] == [0, 1, 2, 3]
    for name in ('action_tail_rmse_K4', 'action_tail_rmse_full20', 'reliable_lt_0p1'):
        assert all(float(row[name]) == float(r[name]) for r in members)
    for rep in ('rgb', 'vae'):
        for signal in ('R4', 'R8', 'R12', 'R4_12'):
            field = f'{rep}_{signal}'
            assert float(row[field]) == float(np.mean([float(r[field]) for r in members]))
assert not seed_groups
errors = np.array([float(r['action_tail_rmse_K4']) for r in rows])
groups = np.array([r['suite'] for r in rows])
subsets = {suite: groups == suite for suite in np.unique(groups)}
subsets['excluding_libero_10'] = groups != 'libero_10'
subsets['excluding_failed_episode'] = np.array([not (r['suite'] == 'libero_10' and r['task'] == '2' and r['episode'] == '1') for r in rows])
results = {}
for subset, mask in subsets.items():
    results[subset] = {'n': int(mask.sum()), 'reliable_fraction': float(np.mean(errors[mask] < .1)), 'metrics': {}}
    for rep in ('rgb', 'vae'):
        for signal in ('R12', 'R4_12'):
            values = np.array([float(r[f'{rep}_{signal}']) for r in rows])[mask]
            auc, ap = classification(values, errors[mask])
            results[subset]['metrics'][f'{rep}_{signal}'] = {'rho': correlation(values, errors[mask]), 'auroc': auc, 'ap': ap}

result = {'supplemental_descriptive_only': True,
          'primary_data_unchanged': True,
          'all_M4_CSV_rows_equal_four_seed_scalar_means': True,
          'all_36_initial_state_vectors_and_instructions_match_reviewed_E16': True,
          'all_E16_worker_artifacts_unchanged': True,
          'E16_reviewed_report_unchanged': True,
          'E16_artifact_hashes': old_review['artifacts'],
          'reliable_count': int(np.sum(errors < .1)),
          'stale_count': int(np.sum(errors >= .1)),
          'total_executed_actions': sum(r['executed_actions'] for r in summary['episode_inventory']),
          'subsets': results}
(HERE / 'SUPPLEMENTAL_REVIEW.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
