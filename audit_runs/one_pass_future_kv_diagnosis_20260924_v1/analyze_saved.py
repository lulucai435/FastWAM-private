"""Offline diagnosis from immutable audit tensors; no model/GPU execution."""
import hashlib
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'one_pass_future_kv_20260924_v1'
OUTPUT = Path('/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def difference(a, b):
    x, y = a.double(), b.double()
    delta = x - y
    return dict(exact=torch.equal(a, b), changed_elements=int((a != b).sum()),
                relative_l2=float(delta.norm() / y.norm().clamp_min(1e-12)),
                rmse=float(delta.square().mean().sqrt()), max_abs=float(delta.abs().max()))


def main():
    torch.set_num_threads(4)
    report = json.loads((OUTPUT / 'RUN_RESULT.json').read_text())
    verification = json.loads((PREVIOUS / 'COLLECTION_VERIFIED.json').read_text())
    assert sha(OUTPUT / 'RUN_RESULT.json') == verification['result_sha256']
    findings = []
    for state in report['states']:
        loaded = {}
        for mode in state['modes']:
            path = OUTPUT / mode['tensor_file']
            assert sha(path) == mode['tensor_sha256']
            loaded[mode['compiled']] = torch.load(path, map_location='cpu', weights_only=True)
        eager, compiled = loaded[False], loaded[True]
        comparisons = {}
        for name, a, b in (
            ('compiled_joint_vs_current', compiled['joint_current'], compiled['baseline_current']),
            ('eager_joint_vs_current', eager['joint_current'], eager['baseline_current']),
            ('compiled_vs_eager_current_only', compiled['baseline_current'], eager['baseline_current']),
            ('compiled_vs_eager_joint', compiled['joint_current'], eager['joint_current']),
        ):
            layers = [dict(layer=i, **{k: difference(a[k][i], b[k][i]) for k in ('video_k', 'video_v')})
                      for i in range(30)]
            first = next((x['layer'] for x in layers if any(not x[k]['exact'] for k in ('video_k', 'video_v'))), None)
            comparisons[name] = dict(first_different_layer=first, layers=layers)
        compiled_record = next(m for m in state['modes'] if m['compiled'])
        s71, s72 = compiled_record['seeds']
        row = dict(suite=state['key'][0], comparisons=comparisons,
                   compiled_action_gap=difference(compiled['joint_action'], compiled['baseline_action']),
                   current_only_compile_gap=difference(compiled['baseline_action'], eager['baseline_action']),
                   reported_seed71_seed72_metrics_identical=s71['layers'] == s72['layers'] and s71['action'] == s72['action'])
        findings.append(row)
        print(state['key'][0], {k: v['first_different_layer'] for k, v in comparisons.items()}, flush=True)
        del loaded, eager, compiled
    result = dict(kind='offline_localization_not_operator_root_cause',
                  input_result_sha256=verification['result_sha256'], states=findings,
                  limitation='No saved intermediate Q/attention/MLP tensors or compiler-generated kernels. Seed72 metrics equality does not prove tensor equality.')
    (HERE / 'OFFLINE_FINDINGS.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
