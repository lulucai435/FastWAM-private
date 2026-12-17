"""Independent read-only CPU recheck; never edits worker/frozen artifacts.

Partial mode verifies only published progress records and makes no policy verdict.
Full mode requires both 36-episode completions and the worker's final artifact.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FROZEN = HERE / 'frozen_v1'
SOURCE = HERE.parent / 'one_pass_future_kv_20260924_v1/source_v1'
RAW = Path('/data/ckpt/FastWAM/audits/20260925_joint_policy_sanity_v1')
SUITES = ('libero_10', 'libero_goal', 'libero_object', 'libero_spatial')
KEYS = {(s, t, e) for s in SUITES for t in range(3) for e in range(3)}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def key(row):
    return row['suite'], row['task'], row['episode']


def quantile(values, probability):
    values = sorted(values)
    position = (len(values)-1)*probability
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi]-values[lo])*(position-lo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    for root, name, digest in ((FROZEN, 'MANIFEST.json', '8fe3ae89fd30b25d43fc6dcd4fc974e949e2615fdac6d1ed829fef7f4baacb94'),
        (SOURCE, 'SOURCE_MANIFEST.json', 'ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3')):
        manifest = read(root / name)
        assert hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest() == digest
        for item in manifest['files']:
            assert sha(root / item['path']) == item['sha256'], item['path']
    inputs = {key(r): r for r in read(FROZEN/'MATCHED_INPUTS.json')['episodes']}
    assert set(inputs) == KEYS
    spec = importlib.util.spec_from_file_location('frozen_scheduler', SOURCE/'src/fastwam/models/wan22/schedulers/scheduler_continuous.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scheduler = module.WanContinuousFlowMatchScheduler()
    timesteps, deltas = scheduler.build_inference_schedule(10, torch.device('cpu'), torch.bfloat16, 5, 1)
    noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
    rows, runtimes, verified_files = {}, {}, []
    for method in ('baseline', 'joint'):
        root = RAW/method
        rows[method] = {}
        if not (root/'runtime.json').exists():
            assert args.partial, 'Missing method runtime'
            continue
        runtime = read(root/'runtime.json')
        runtimes[method] = runtime
        assert runtime['harness_sha256'] == sha(FROZEN/'MANIFEST.json')
        assert runtime['inputs_sha256'] == sha(FROZEN/'MATCHED_INPUTS.json')
        assert runtime['gpu'] == 'NVIDIA H100 80GB HBM3'
        s = runtime['settings']
        assert s['execution_horizon'] == 16 and s['action_horizon'] == 32 and s['action_n'] == 10
        assert s['seed'] == 42 and s['sigma_shift'] == 5 and s['num_steps_wait'] == 30
        assert s['emulate_precision_casts'] is False and s['compiled'] is True and s['dtype'] == 'bfloat16'
        if args.partial:
            inventory = read(root/'PROGRESS.json') if (root/'PROGRESS.json').exists() else []
        else:
            completion = read(root/'COMPLETE.json')
            assert sha(root/'runtime.json') == completion['runtime_sha256']
            inventory = completion['episodes']
            assert len(inventory) == 36
        for entry in inventory:
            assert Path(entry['file']).name == entry['file']
            path = root/entry['file']
            assert sha(path) == entry['sha256'], path
            row = read(path)
            k = key(row)
            assert k in KEYS and k not in rows[method]
            assert row['method'] == method and row['complete'] is True and type(row['success']) is bool
            assert row['settings'] == s and row['initial_state'] == inputs[k]['initial_state']
            assert row['instruction'] == inputs[k]['instruction']
            assert row['termination_reason'] == ('success' if row['success'] else 'max_steps')
            total = 0
            for index, plan in enumerate(row['plans']):
                assert plan['plan_index'] == index
                assert plan['prefill_token_counts'] == [98 if method == 'baseline' else 294]
                assert plan['action_cache_token_counts'] == [98]*10
                assert plan['action_mask_shapes'] == [[32, 130]]*10
                assert plan['current_cannot_see_future'] is True and plan['emulate_precision_casts'] is False
                assert plan['future_noise_seed'] == (71 if method == 'joint' else None)
                sampling = plan['sampling']
                assert sampling['requested_nfe'] == sampling['actual_nfe'] == 10 and sampling['start_sigma'] == 1
                assert torch.equal(torch.tensor(sampling['initial_noise']), noise)
                # infer_action records this state BEFORE casting to model BF16.
                assert torch.equal(torch.tensor(sampling['initial_flow_state']), noise)
                assert torch.equal(torch.tensor(sampling['timesteps']), timesteps.float())
                assert torch.equal(torch.tensor(sampling['deltas']), deltas.float())
                action = np.asarray(plan['normalized_action'])
                assert action.shape == (32, 7) and np.isfinite(action).all()
                n = len(plan['executed_actions'])
                assert 1 <= n <= 16 and (index == len(row['plans'])-1 or n == 16)
                assert np.array_equal(np.array(plan['executed_actions'], dtype=np.float32),
                                      np.array(plan['execution_action'][:n], dtype=np.float32))
                total += n
            assert total == row['control_steps'] and total > 0
            limit = 700 if k[0] == 'libero_10' else 400
            assert total <= limit and (row['success'] or total == limit)
            rows[method][k] = row
            verified_files.append(dict(file=str(path), sha256=entry['sha256']))
    if len(runtimes) == 2:
        assert runtimes['baseline']['settings'] == runtimes['joint']['settings']
    result = dict(complete=False, files=verified_files,
        episodes_verified={m:len(v) for m,v in rows.items()},
        plans_verified={m:sum(len(r['plans']) for r in v.values()) for m,v in rows.items()})
    if not args.partial:
        assert all(set(v) == KEYS for v in rows.values())
        marker, summary = read(RAW/'COLLECTION_COMPLETE.json'), read(RAW/'SUMMARY.json')
        assert marker['episodes'] == 72
        assert sha(RAW/'SUMMARY.json') == marker['summary_sha256'] and sha(RAW/'RESULTS.md') == marker['report_sha256']
        outcomes = Counter(dict(both_success=0, baseline_only=0, joint_only=0, both_fail=0))
        errors = []
        for k in sorted(KEYS):
            a, b = rows['baseline'][k], rows['joint'][k]
            name = ('both_success' if a['success'] and b['success'] else 'baseline_only' if a['success'] else
                    'joint_only' if b['success'] else 'both_fail')
            outcomes[name] += 1
            pa, pb = a['plans'][0], b['plans'][0]
            for field in ('observation_sha256', 'proprio_sha256', 'conditioning_sha256', 'action_noise_sha256'):
                assert len(pa[field]) == 64 and pa[field] == pb[field]
            pairs = zip(np.ravel(pa['normalized_action']), np.ravel(pb['normalized_action']))
            errors.append(math.sqrt(math.fsum((float(a)-float(b))**2 for a,b in pairs)/224))
        assert dict(outcomes) == summary['matched_outcomes']
        groups = [('overall', None, KEYS)]
        groups += [('per_suite', s, {k for k in KEYS if k[0] == s}) for s in SUITES]
        groups += [('per_task', f'{s}/task{t}', {k for k in KEYS if k[:2] == (s,t)}) for s in SUITES for t in range(3)]
        for section, label, keys in groups:
            reported = summary[section] if label is None else summary[section][label]
            for method in rows:
                successes = sum(rows[method][k]['success'] for k in keys)
                assert reported[method] == dict(successes=successes, episodes=len(keys), sr=successes/len(keys))
        metrics = dict(n=36, mean=math.fsum(errors)/36, median=quantile(errors,.5),
                       p90=quantile(errors,.9), p95=quantile(errors,.95), maximum=max(errors))
        for k,v in metrics.items():
            assert math.isclose(v, summary['first_plan_action_rmse'][k], rel_tol=1e-12, abs_tol=1e-15)
        passed = abs(outcomes['baseline_only']-outcomes['joint_only']) <= 1 and outcomes['baseline_only']+outcomes['joint_only'] <= 2
        assert summary['policy_sanity'] == marker['policy_sanity'] == ('PASS' if passed else 'FAIL')
        assert summary['recommend_proceed'] == ('YES' if passed else 'NO')
        result.update(complete=True, matched_outcomes=dict(outcomes), first_plan_action_rmse=metrics,
                      policy_sanity=summary['policy_sanity'], summary_sha256=sha(RAW/'SUMMARY.json'))
    output = HERE/('PARTIAL_RECHECK.json' if args.partial else 'COLLECTION_VERIFIED.json')
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()
