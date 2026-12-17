"""Independently check source data, reported oracle numbers and artifact links.

This is a CPU design audit, not a model, runtime, or performance test.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    documents = {name: read(HERE / name) for name in (
        'PIPELINE.json', 'RUNTIME_DESIGN.json', 'SIGNAL_DESIGN.json',
        'EVIDENCE_AND_EXPERIMENTS.json', 'RUNTIME_CHECK.json')}
    pipeline = documents['PIPELINE.json']
    evidence = documents['EVIDENCE_AND_EXPERIMENTS.json']['new_two_arm_cpu_diagnostic']
    for filename, expected in evidence['sources_sha256'].items():
        assert sha(REPO / filename) == expected, filename
    assert pipeline['candidate_bank']['low']['name'] == 'exchange1'
    assert pipeline['candidate_bank']['high']['name'] == 'global50'
    assert pipeline['candidate_bank']['prefix_fresh_block_calls'] == 33
    assert pipeline['primary_signal']['probe_sites'] == [[0, 2], [1, 2]]
    assert documents['SIGNAL_DESIGN.json']['decision']['prefix_calls'] == 33
    assert documents['RUNTIME_DESIGN.json']['budget_contract']['development_average_call_target'] == 150
    assert documents['RUNTIME_CHECK.json']['status'] == 'PASS'

    verified = {}
    base = REPO / 'audit_runs/dynamic_budget_value_20261103_v1'
    for dataset_name, splits in (
        ('development_dataset', ('train', 'validation')),
        ('test_dataset', ('test',)),
    ):
        folder = base / dataset_name
        metadata = read(folder / 'DATASET.json')
        names = metadata['candidate_names']
        low, high = names.index('exchange1'), names.index('global50')
        with np.load(folder / 'DATASET.npz', allow_pickle=False) as arrays:
            errors = arrays['rmse8']
            calls = arrays['calls']
            assert np.all(calls[:, low] == 138) and np.all(calls[:, high] == 165)
            for split in splits:
                indices = [i for i, state in enumerate(metadata['states'])
                           if state['split'] == split]
                assert indices, (dataset_name, split)
                lo, hi = errors[indices, low], errors[indices, high]
                gains = lo - hi
                count = len(indices)
                high_count = (150 - 138) * count // 27
                assert high_count <= np.count_nonzero(gains > 0)
                random_error = lo.mean() - high_count / count * gains.mean()
                oracle_error = lo.mean() - np.sort(gains)[-high_count:].sum() / count
                actual = dict(
                    high_count=high_count,
                    low_count=count - high_count,
                    actual_mean_calls=138 + 27 * high_count / count,
                    state_blind_random_expected_rmse8=float(random_error),
                    offline_same_histogram_oracle_rmse8=float(oracle_error),
                    oracle_relative_improvement_over_blind=float(
                        (random_error - oracle_error) / random_error),
                )
                reported = evidence['results'][split]
                assert reported['n'] == count
                assert reported['low_better_count'] == np.count_nonzero(gains < 0)
                assert reported['high_better_count'] == np.count_nonzero(gains > 0)
                for name, value in actual.items():
                    np.testing.assert_allclose(
                        value, reported['budget_150_exact_histogram'][name],
                        rtol=1e-12, atol=1e-14, err_msg=f'{split}/{name}')
                verified[split] = actual

    links = re.findall(r'\]\(([^)]+)\)', (HERE / 'REPORT_ZH.md').read_text())
    for target in links:
        assert (HERE / target).is_file(), target
    paths = [HERE / name for name in documents] + [HERE / 'REPORT_ZH.md', Path(__file__),
             HERE / 'check_runtime_contracts.py', HERE / 'signal_probe_check.py']
    result = dict(
        status='PASS', scope='CPU source-data and design consistency audit only',
        json_documents=len(documents), local_report_links=len(links),
        raw_two_arm_oracle_recomputed=verified,
        artifact_sha256={path.name: sha(path) for path in paths},
        model_loaded=False, gpu_used=False,
        unverified=['native probe non-interference', 'BF16 feature stability',
                    'compiled inference and net latency', 'new signal prediction gain',
                    'dynamic closed-loop SR'],
    )
    (HERE / 'LOCAL_VALIDATION.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='PASS', json_documents=len(documents),
                         independently_recomputed_splits=list(verified),
                         model_loaded=False, gpu_used=False)))


if __name__ == '__main__':
    main()
