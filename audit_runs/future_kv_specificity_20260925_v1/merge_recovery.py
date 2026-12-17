"""Fail-closed collection of all 36 missing B scores after authorized GPU replay.

Never accepts a shrunk cohort or relaxed replay equivalence. Does not submit a
job or change its state. Full scientific interpretation is a separate step.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import HERE, PREVIOUS, RAW, catalog, direct_distance, read, save, sha


def tensor_sha(x):
    import hashlib
    x = x.detach().cpu().contiguous()
    return hashlib.sha256(str((str(x.dtype), list(x.shape))).encode() + x.view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recovery', type=Path, required=True)
    parser.add_argument('--cpu', type=Path, default=HERE / 'cpu_v1')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cat = catalog()
    plan = read(HERE / 'SUBMISSION_PLAN.json')
    assert plan['authorized'], 'New GPU submission authorization must be recorded before collection'
    job = read(HERE / 'JOB_COMPLETION.json')
    assert job['state'] == 'SUCCEEDED'
    assert Path(plan['output']) == args.recovery
    complete = read(args.recovery / 'RECOVERY_COMPLETE.json')
    runtime = read(args.recovery / 'runtime.json')
    assert sha(args.recovery / 'runtime.json') == complete['runtime_sha256']
    assert runtime['manifest_sha256'] == plan['harness_manifest_sha256'] == sha(HERE / 'frozen_v1/MANIFEST.json')
    assert runtime['input_selection_sha256'] == sha(HERE / 'frozen_v1/RECOVERY_INPUTS.json')
    assert runtime['environment_steps'] == runtime['training_steps'] == 0
    assert runtime['measured_calls'] == 48 and runtime['action_nfe'] == 480
    assert runtime['warmup_calls'] == 3 and runtime['warmup_action_nfe'] == 30
    assert runtime['compiled'] and not runtime['emulate_precision_casts'] and runtime['dtype'] == 'bfloat16'
    assert 'H100' in runtime['gpu']
    old_runtime = read(RAW / 'runtime.json')
    for field in ('torch', 'cuda', 'checkpoint_sha256', 'stats_sha256', 'production_source_sha256'):
        assert runtime[field] == old_runtime[field], field
    assert complete['exact_merge_gates_passed'] and complete['recovered'] == 36 and complete['overlap_controls'] == 12
    selection = read(HERE / 'frozen_v1/RECOVERY_INPUTS.json')
    missing_ids = {s['id'] for s in selection['missing']}
    control_ids = {s['id'] for s in selection['controls']}
    assert len(missing_ids) == 36 and len(control_ids) == 12 and not (missing_ids & control_ids)
    assert len(complete['states']) == 48
    recovered = {}
    seen = set()
    for item in complete['states']:
        path = args.recovery / item['file']
        assert sha(path) == item['sha256']
        row = read(path)
        sid = row['id']
        assert sid not in seen and sid in missing_ids | control_ids
        seen.add(sid)
        assert row['key'] == cat['states'][sid]['key']
        assert row['source_sha256'] == cat['states'][sid]['sha256']
        old_path = RAW / f'state{sid:04d}.json'
        assert sha(old_path) == row['old_record_sha256']
        old = read(old_path)
        for field in ('original_future1_exact_equal', 'original_action_exact_equal',
                      'original_conditioning_exact_equal', 'original_input_hashes_equal',
                      'latent_equal_original', 'sampling_equal_original', 'global_rng_unchanged'):
            assert row[field] is True, (sid, field)
        assert row['compile_graphs_delta'] == 0
        assert row['trace']['prefill'] == [dict(tokens=294, current_tokens=98,
            current_cannot_see_future=True, future_can_see_all=True)]
        assert len(row['trace']['action']) == 10
        for call in row['trace']['action']:
            assert call['key_shapes'] == call['value_shapes'] == [[1, 98, 3072]] * 30
            assert call['mask_shape'] == [32, 130]
        if sid in control_ids:
            assert row['overlap_control'] and row['original_current_exact_equal'] is True
            entry = old['current']
            p = RAW / 'kv' / entry['file']
        else:
            assert not row['overlap_control'] and row['original_current_exact_equal'] is None
            assert old['current'] is None
            entry = row['current']
            p = args.recovery / 'kv' / entry['file']
        assert sha(p) == entry['sha256']
        data = torch.load(p, map_location='cpu', weights_only=True)
        assert data['identity'] == entry['identity'] == row['key']
        assert data['kind'] == entry['kind'] == 'current' and data['seed'] == entry['seed'] == 71
        tensor = data['kv']
        assert tensor.shape == (30, 2, 98, 3072) and tensor.dtype == torch.bfloat16
        assert torch.isfinite(tensor).all() and tensor_sha(tensor) == row['current_tensor_sha256']
        if sid in missing_ids:
            recovered[sid] = tensor[19, 1].float().numpy().copy().ravel()
    assert seen == missing_ids | control_ids
    assert sha(args.cpu / 'fixed_scores.npz') == read(args.cpu / 'CPU_VERIFIED.json')['score_file_sha256']
    with np.load(args.cpu / 'fixed_scores.npz', allow_pickle=False) as data:
        b = data['B_partial'].copy()
    expected_missing = {t['previous_state'] for i, t in enumerate(cat['transitions']) if not np.isfinite(b[i])}
    assert expected_missing == missing_ids == set(recovered)
    for i, t in enumerate(cat['transitions']):
        if not np.isfinite(b[i]):
            row = read(RAW / f"state{t['current_state']:04d}.json")
            entry = row['current']
            p = RAW / 'kv' / entry['file']
            assert sha(p) == entry['sha256']
            data = torch.load(p, map_location='cpu', weights_only=True)
            assert data['identity'] == t['key'] and data['kind'] == 'current' and data['seed'] == 71
            target = data['kv'][19, 1].float().numpy().copy().ravel()
            b[i] = direct_distance(recovered[t['previous_state']], target)
    assert b.shape == (372,) and np.isfinite(b).all()
    output = HERE / 'complete_B.npz'
    np.savez(output, B=b, transition_keys=np.array([str(t['key']) for t in cat['transitions']]))
    save(HERE / 'RECOVERY_VERIFIED.json', dict(recovered=36, overlap_controls=12, transitions=372,
         all_B_finite=True, complete_B_sha256=sha(output), recovery_job=job['job_id'],
         recovery_manifest_sha256=sha(args.recovery / 'RECOVERY_COMPLETE.json'),
         cpu_scores_sha256=sha(args.cpu / 'fixed_scores.npz'), scientific_review_complete=False))
    print('RECOVERY_MERGE_VERIFIED: B available for all 372 transitions', flush=True)


if __name__ == '__main__':
    main()
