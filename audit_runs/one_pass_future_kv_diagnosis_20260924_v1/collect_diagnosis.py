"""Read-only CPU verification of the completed diagnostic's saved tensors."""
import hashlib
import json
import math
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RAW = Path('/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_diagnosis_v1')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def diff(a, b):
    a, b = a.double(), b.double()
    assert a.shape == b.shape
    d = a - b
    return dict(exact=torch.equal(a, b), changed_elements=int((a != b).sum()),
                finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
                relative_l2=float(d.norm() / b.norm().clamp_min(1e-12)),
                max_abs=float(d.abs().max()), rmse=float(d.square().mean().sqrt()))


def kv(value):
    cache = value['video_probe_cache']
    return cache['video_k'], cache['video_v']


def compare(a, b):
    assert len(a[0]) == len(b[0]) == 30
    return [dict(layer=i, **{name: diff(a[j][i][:, :98], b[j][i][:, :98])
                             for j, name in enumerate(('k', 'v'))}) for i in range(30)]


def summary(rows):
    return dict(all_exact=all(r[k]['exact'] for r in rows for k in ('k', 'v')),
                first_different_layer=next((r['layer'] for r in rows
                    if not (r['k']['exact'] and r['v']['exact'])), None),
                max_relative_l2=max(r[k]['relative_l2'] for r in rows for k in ('k', 'v')))


def agrees(actual, expected):
    # CPU reduction order can differ across worker/local thread counts.
    # Boolean exactness and changed-element counts must still match exactly.
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(agrees(v, expected[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(agrees(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, float):
        return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15)
    return actual == expected


def main():
    torch.set_num_threads(4)
    report = json.loads((RAW / 'DIAGNOSIS_RESULT.json').read_text())
    assert report['execution_complete']
    manifest = json.loads((HERE / 'frozen_v1/MANIFEST.json').read_text())
    for row in manifest['files']:
        assert sha(HERE / 'frozen_v1' / row['path']) == row['sha256']
    for row in report['artifacts']:
        assert sha(RAW / row['file']) == row['sha256'], row['file']
    print('Verified all 33 saved tensor hashes and 7 frozen harness files.', flush=True)

    def read(name):
        return torch.load(RAW / (name + '.pt'), map_location='cpu', weights_only=True)

    checked = {}

    def check(name, actual, expected):
        assert agrees(actual, expected), name
        checked[name] = summary(actual) if isinstance(actual, list) else actual

    base, joint = read('base'), read('joint71')
    repro = report['phases']['reproduction']
    check('original_gap', compare(kv(joint), kv(base)), repro['original_gap'])
    check('original_action_gap', diff(joint['action'], base['action']), repro['original_action_gap'])
    for name in ('joint72', 'zero', 'joint71_repeat'):
        value = read(name)
        expected = repro['fixed_shape_noise_tests'][name]
        check(name + '_kv', compare(kv(value), kv(joint)), expected['kv'])
        check(name + '_action', diff(value['action'], joint['action']), expected['action'])
        del value
    value = read('base_after_joint')
    check('reverse_base_kv', compare(kv(value), kv(base)), repro['reverse_order_base'])
    check('reverse_base_action', diff(value['action'], base['action']), repro['reverse_order_base_action'])
    del value
    print('Verified direct noise/repeat/order comparisons.', flush=True)

    a, b = read('instrumented_base'), read('instrumented_joint71')
    instrumentation = report['phases']['instrumentation']
    check('instrumented_base_fidelity', compare(a, kv(base)), instrumentation['fidelity']['base'])
    check('instrumented_joint_fidelity', compare(b, kv(joint)), instrumentation['fidelity']['joint71'])
    stages = {k: diff(b[2][k][:, :98], v[:, :98]) for k, v in a[2].items()}
    assert agrees(stages, instrumentation['stage_comparisons'])
    checked['instrumented_stages'] = dict(count=len(stages), all_exact=all(v['exact'] for v in stages.values()))
    del a, b
    for name, expected in report['phases']['matched_operator_inputs'].items():
        values = read(name)
        actual = (dict(padded_keys=diff(values[1], values[0]),
                       padded_queries_and_keys=diff(values[2][:, :98], values[0]))
                  if len(values) == 3 else diff(values[1][:, :98], values[0]))
        check(name, actual, expected)
        del values
    for name, expected in report['phases']['interventions'].items():
        value = read('intervention_' + name)
        for key, actual in (
            ('gap', compare(value['joint71'], value['base'])),
            ('baseline_vs_original', compare(value['base'], kv(base))),
            ('joint_vs_original', compare(value['joint71'], kv(joint))),
        ):
            check(name + '_' + key, actual, expected[key])
        del value

    result = dict(job='pt-ufdawa4g', collection_verified=True,
                  result_sha256=sha(RAW / 'DIAGNOSIS_RESULT.json'),
                  tensor_artifacts_verified=len(report['artifacts']),
                  frozen_harness_files_verified=len(manifest['files']),
                  checks=checked,
                  limitation='Single state. Instrumentation changes original compiled numerics. '
                             'No exact originating kernel attribution; no corrected action or timing test.')
    (HERE / 'COLLECTION_VERIFIED.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in checked.items() if k.endswith('_gap')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
