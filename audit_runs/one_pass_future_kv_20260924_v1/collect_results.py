"""Read-only verification of GPU outputs; write collection artifacts locally.

No GPU or model loading. Seed 71 tensors are independently checked in float64;
seed 72 has worker metrics/traces only, not independently saved tensors.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
OUTPUT = Path('/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def compare(actual, reference):
    a, b = actual.double().flatten(), reference.double().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    d = a - b
    return dict(relative_l2=float(d.norm() / b.norm()),
                cosine_similarity=float(torch.dot(a, b) / (a.norm() * b.norm())),
                max_abs_diff=float(d.abs().max()), mean_abs_diff=float(d.abs().mean()),
                rmse=float(d.square().mean().sqrt()))


def main():
    torch.set_num_threads(4)
    report = json.loads((OUTPUT / 'RUN_RESULT.json').read_text())
    assert report['rollouts'] == 0 and report['passed'] is False
    assert report['thresholds'] == dict(relative_l2=.01, cosine_min=.9999, action_rmse=.001)
    source = RUN / 'source_v1'
    manifest = json.loads((source / 'SOURCE_MANIFEST.json').read_text())
    digest = hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest()
    assert digest == manifest['content_sha256'] == 'ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3'
    for entry in manifest['files']:
        assert sha(source / entry['path']) == entry['sha256']
    assert len(report['states']) == 4
    assert {s['key'][0] for s in report['states']} == {'libero_10', 'libero_goal', 'libero_object', 'libero_spatial'}
    rows, table, files = [], [], []
    aggregate = {False: [[], []], True: [[], []]}
    for state in report['states']:
        assert state['key'][1:] == [0, 0, 0]
        assert [m['compiled'] for m in state['modes']] == [False, True]
        for mode in state['modes']:
            compiled = mode['compiled']
            name = mode['tensor_file']
            assert Path(name).name == name
            path = OUTPUT / name
            assert sha(path) == mode['tensor_sha256']
            data = torch.load(path, map_location='cpu', weights_only=True)
            files.append(dict(path=str(path), sha256=mode['tensor_sha256']))
            assert mode['serialization_exact']
            assert data['sampling']['actual_nfe'] == 10
            expected_noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
            assert torch.equal(data['sampling']['initial_noise'], expected_noise)
            a, b = data['joint_current'], data['baseline_current']
            assert a['first_frame_latents'].shape == (1, 48, 1, 14, 28)
            assert a['tokens_per_frame'] == b['tokens_per_frame'] == 98
            for key in ('context', 'context_mask', 'video_context', 'video_context_mask', 'first_frame_latents'):
                assert torch.equal(a[key], b[key])
            assert a['video_context_mask'].shape[1] == 98
            future = data['future']
            assert future['sigma'] == 1 and future['timestep'] == 1000
            noise = torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(71)).bfloat16()
            assert torch.equal(future['input_noise'], noise)
            assert [s['native_slot'] for s in future['slots']] == [1, 2]
            for slot in future['slots']:
                for kind in ('video_k', 'video_v'):
                    assert len(slot[kind]) == 30
                    assert all(x.shape == (1, 98, 3072) and torch.isfinite(x).all() for x in slot[kind])
            assert not torch.equal(future['slots'][0]['video_k'][0], future['slots'][1]['video_k'][0])
            assert [s['future_noise_seed'] for s in mode['seeds']] == [71, 72]
            independent_pass = True
            for kind in ('video_k', 'video_v'):
                assert len(a[kind]) == len(b[kind]) == 30
                for layer, (actual, reference) in enumerate(zip(a[kind], b[kind])):
                    assert actual.shape == reference.shape == (1, 98, 3072)
                    metrics = compare(actual, reference)
                    original = mode['seeds'][0]['layers'][layer][kind]
                    for metric, value in metrics.items():
                        tolerance = 5e-5 if metric == 'cosine_similarity' else 1e-6
                        assert abs(value - original[metric]) < tolerance, (name, layer, kind, metric)
                    independent_pass &= metrics['relative_l2'] <= .01 and metrics['cosine_similarity'] >= .9999
                    rows.append(dict(suite=state['key'][0], compiled=compiled, seed=71,
                                     layer=layer, kind=kind, **metrics))
            action = compare(data['joint_action'], data['baseline_action'])
            assert abs(action['rmse'] - mode['seeds'][0]['action']['rmse']) < 1e-8
            assert independent_pass == mode['seeds'][0]['checks']['current_kv_invariance']
            assert (action['rmse'] <= .001) == mode['seeds'][0]['checks']['action_invariance']
            for seed in mode['seeds']:
                checks = seed['checks']
                assert all(v for k, v in checks.items() if k not in ('current_kv_invariance', 'action_invariance'))
                assert seed['passed'] == all(checks.values())
                assert len(seed['layers']) == 30
                trace = seed['trace']
                assert len(trace['prefill']) == 1
                assert trace['prefill'][0] == dict(tokens=294, current_tokens=98,
                    current_cannot_see_future=True, future_can_see_all=True)
                assert len(trace['action']) == 10
                for call in trace['action']:
                    assert call['key_shapes'] == call['value_shapes'] == [[1, 98, 3072]] * 30
                    assert call['mask_shape'] == [32, 130]
            timing = mode['timing']
            assert timing['passed'] and timing['compile_graphs_delta'] == 0
            assert timing['warmup_pairs'] == 5 and timing['measured_pairs'] == 30
            for i, kind in enumerate(('current_only', 'joint')):
                samples = timing[kind]['samples_ms']
                assert len(samples) == 30 and all(np.isfinite(x) and x > 0 for x in samples)
                assert abs(float(np.mean(samples)) - timing[kind]['mean_ms']) < 1e-10
                aggregate[compiled][i].extend(samples)
            assert abs(timing['ratio_means'] - timing['joint']['mean_ms'] / timing['current_only']['mean_ms']) < 1e-10
            table.append(dict(suite=state['key'][0], compiled=compiled, kv_pass=independent_pass,
                              action_rmse=action['rmse'], **{k: timing[k]['mean_ms'] for k in ('current_only', 'joint')}))
            print('VERIFIED', name, 'KV', independent_pass, 'action RMSE', action['rmse'], flush=True)
            del data
    with (RUN / 'PER_LAYER_SEED71.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(collection_verified=True, audit_passed=False,
        source_content_sha256=digest, result_sha256=sha(OUTPUT / 'RUN_RESULT.json'),
        independent_tensor_comparisons=8, independent_layer_kv_comparisons=len(rows),
        seed72_evidence='worker metrics and traces only; no independently saved seed72 tensors',
        files=files, table=table, timing={str(k): dict(current_ms=float(np.mean(v[0])),
            joint_ms=float(np.mean(v[1])), ratio=float(np.mean(v[1]) / np.mean(v[0]))) for k, v in aggregate.items()})
    (RUN / 'COLLECTION_VERIFIED.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary['timing'], indent=2))


if __name__ == '__main__':
    main()
