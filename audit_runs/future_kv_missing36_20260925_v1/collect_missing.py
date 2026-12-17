"""Fill exactly 36 missing B entries under the user's revised recovery policy.

No action/KV overlap equivalence check. Existing scores and labels are immutable.
Requires a successful authorized job and complete, valid provenance/artifacts.
"""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'frozen_v1'))
from common import PREVIOUS, RAW, catalog, direct_distance, module, read, save, sha
from validate_missing import verify


def main():
    torch.set_num_threads(2)
    cat, selection = verify()
    plan = read(HERE / 'SUBMISSION_PLAN.json')
    job = read(HERE / 'JOB_COMPLETE.json')
    assert plan['authorized'] and job['platform_state'] == 'SUCCEEDED'
    assert job['job_id'] == read(HERE / 'SUBMISSION_RESULT.json')['job_id']
    root = Path(plan['output'])
    complete = read(root / 'RECOVERY_COMPLETE.json')
    runtime = read(root / 'runtime.json')
    assert sha(root / 'runtime.json') == complete['runtime_sha256']
    assert runtime['manifest_sha256'] == plan['harness_manifest_sha256'] == sha(HERE / 'frozen_v1/MANIFEST.json')
    assert runtime['input_selection_sha256'] == sha(HERE / 'frozen_v1/MISSING_INPUTS.json')
    assert runtime['environment_steps'] == runtime['training_steps'] == 0
    assert complete['counts'] == read(root / 'COUNTS.json') == dict(warmup_calls=3, measured_calls=36, completed_action_nfe=390)
    assert runtime['compiled'] and not runtime['emulate_precision_casts'] and runtime['dtype'] == 'bfloat16'
    old_runtime = read(RAW / 'runtime.json')
    for field in ('torch', 'cuda', 'checkpoint_sha256', 'stats_sha256', 'production_source_sha256'):
        assert runtime[field] == old_runtime[field]
    assert complete['recovered'] == 36 and complete['overlap_controls'] == 0 and complete['exact_replay_gate'] is False
    missing_ids = {s['id'] for s in selection['missing']}
    assert len(complete['states']) == 36
    recovered = {}
    for item in complete['states']:
        assert Path(item['file']).name == item['file']
        path = root / item['file']
        assert sha(path) == item['sha256']
        row = read(path)
        sid = row['id']
        assert sid in missing_ids and sid not in recovered
        assert row['key'] == cat['states'][sid]['key']
        assert row['source_sha256'] == cat['states'][sid]['sha256']
        old_path = RAW / f'state{sid:04d}.json'
        assert sha(old_path) == row['old_record_sha256'] and read(old_path)['current'] is None
        assert row['overlap_control'] is False and row['exact_replay_gate'] is False
        assert all(row[k] is None for k in ('original_action_exact_equal', 'original_future1_exact_equal', 'original_current_exact_equal'))
        assert all(row[k] is True for k in ('original_conditioning_exact_equal', 'original_input_hashes_equal',
            'latent_equal_original', 'sampling_equal_original', 'global_rng_unchanged'))
        assert row['trace']['prefill'] == [dict(tokens=294, current_tokens=98, current_cannot_see_future=True, future_can_see_all=True)]
        assert len(row['trace']['action']) == 10
        for call in row['trace']['action']:
            assert call['key_shapes'] == call['value_shapes'] == [[1, 98, 3072]] * 30
            assert call['mask_shape'] == [32, 130]
        entry = row['current']
        assert Path(entry['file']).name == entry['file']
        p = root / 'kv' / entry['file']
        assert sha(p) == entry['sha256']
        data = torch.load(p, map_location='cpu', weights_only=True)
        assert data['identity'] == entry['identity'] == row['key']
        assert data['kind'] == entry['kind'] == 'current' and data['seed'] == entry['seed'] == 71
        tensor = data['kv']
        assert tensor.shape == (30, 2, 98, 3072) and tensor.dtype == torch.bfloat16 and torch.isfinite(tensor).all()
        import hashlib
        digest = hashlib.sha256(str((str(tensor.dtype), list(tensor.shape))).encode() + tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        assert digest == row['current_tensor_sha256']
        recovered[sid] = tensor[19, 1].float().numpy().copy().ravel()
    assert set(recovered) == missing_ids
    cpu = HERE.parent / 'future_kv_specificity_20260925_v1/cpu_v1'
    checked = read(cpu / 'CPU_VERIFIED.json')
    assert sha(cpu / 'fixed_scores.npz') == checked['score_file_sha256']
    assert sha(cpu / 'PARTIAL_SUMMARY.json') == checked['summary_sha256']
    with np.load(cpu / 'fixed_scores.npz', allow_pickle=False) as data:
        before = data['B_partial'].copy()
    missing_mask = ~np.isfinite(before)
    assert missing_mask.sum() == 36 and np.isfinite(before).sum() == 336
    assert {t['previous_state'] for i, t in enumerate(cat['transitions']) if missing_mask[i]} == missing_ids
    b = before.copy()
    for i, t in enumerate(cat['transitions']):
        if not missing_mask[i]:
            continue
        row = read(RAW / f"state{t['current_state']:04d}.json")
        entry = row['current']
        path = RAW / 'kv' / entry['file']
        assert sha(path) == entry['sha256']
        data = torch.load(path, map_location='cpu', weights_only=True)
        assert data['identity'] == t['key'] and data['kind'] == 'current' and data['seed'] == 71
        b[i] = direct_distance(recovered[t['previous_state']], data['kv'][19, 1].float().numpy().ravel())
    assert np.array_equal(b[~missing_mask], before[~missing_mask]) and np.isfinite(b).all()
    output = HERE / 'complete_B.npz'
    with output.open('xb') as handle:
        np.savez(handle, B=b, supplemented=missing_mask,
                 transition_keys=np.array([str(t['key']) for t in cat['transitions']]))
    tr = cat['transitions']
    k4 = np.array([t['k4_rmse'] for t in tr])
    full = np.array([t['full16_rmse'] for t in tr])
    tasks = np.array([f"{t['key'][0]}/task{t['key'][1]}" for t in tr])
    stats = module('supplement_stats', PREVIOUS / 'frozen_v2/analysis.py')
    independent = module('supplement_independent', PREVIOUS / 'recheck.py')

    def measured(mask):
        row = stats.describe(b[mask], k4[mask], full[mask], tasks[mask])
        for field, value in independent.metrics(b[mask], k4[mask], full[mask], tasks[mask]).items():
            independent.close(value, row[field])
        return row

    metrics = measured(np.ones(372, dtype=bool))
    metrics['per_task'] = {task: measured(tasks == task) for task in sorted(set(tasks))}
    signs = dict(positive=0, negative=0, zero=0, undefined=0)
    for row in metrics['per_task'].values():
        value = row['rho_k4']
        signs['undefined' if value is None else 'positive' if value > 0 else 'negative' if value < 0 else 'zero'] += 1
    metrics['task_signs'] = signs
    partial = read(cpu / 'PARTIAL_SUMMARY.json')
    save(HERE / 'FULL_SUMMARY.json', dict(transitions=372, A=partial['A'], B=metrics, C=partial['C'],
        fixed_signal='l19/V/relative_l2', supplemented_B_entries=36, untouched_B_entries=336,
        overlap_controls=0, exact_replay_gate=False, recovery_job=job['job_id'],
        complete_B_sha256=sha(output), cpu_scores_sha256=sha(cpu / 'fixed_scores.npz'),
        recovery_manifest_sha256=sha(root / 'RECOVERY_COMPLETE.json'),
        provenance='36 episode-initial source caches supplemented in a separate compiled process without overlap equivalence validation',
        numerical_collection_complete=True, scientific_review_complete=False))
    print('MISSING36_COLLECTION_PASS: 36 B entries filled, 336 B entries unchanged; metrics independently checked')


if __name__ == '__main__':
    main()
