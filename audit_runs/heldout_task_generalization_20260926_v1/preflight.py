"""Read-only source/cohort preflight; never opens an environment or runs inference."""
import hashlib
import json

from common import (HERE, COLLECTION_SOURCE, FEATURE_SOURCE, COLLECTION_SHA, FEATURE_SHA,
                    DEVELOPMENT_INPUT_SHA, REFERENCE, LIBERO, SUITES, read, sha, source_manifest)


def verify():
    manifest = read(HERE / 'MANIFEST.json')
    assert hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest() == manifest['content_sha256']
    for item in manifest['files']:
        assert sha(HERE / item['path']) == item['sha256']
    for item in read(HERE / 'EXTERNAL_FILES.json'):
        assert sha(item['path']) == item['sha256'], item['path']
    source_manifest(COLLECTION_SOURCE, COLLECTION_SHA)
    source_manifest(FEATURE_SOURCE, FEATURE_SHA)
    assert sha(REFERENCE / 'INPUTS.json') == DEVELOPMENT_INPUT_SHA
    cohort = read(HERE / 'COHORT.json')
    assert cohort['episodes'] == 84 and len(cohort['tasks']) == 28 and cohort['task_order_index'] == 0
    expected = [(s, t) for s in SUITES for t in range(3, 10)]
    assert [(r['suite'], r['task']) for r in cohort['tasks']] == expected
    assert (HERE / 'tasks.csv').read_text() == ''.join(f'{s},{t}\n' for s, t in expected)
    assert set(expected).isdisjoint({tuple(r['key'][:2]) for r in read(REFERENCE / 'INPUTS.json')['episodes']})
    assert cohort['signal'] == dict(layer=19, feature='V', metric='relative_l2', sign='positive_error',
        seeds=[71, 72, 73, 74], aggregation='mean_of_scalar_distances')
    assert sha(LIBERO / 'benchmark/libero_suite_task_map.py') == cohort['task_map_sha256']
    assert sha(LIBERO / 'benchmark/__init__.py') == cohort['benchmark_code_sha256']
    for task in cohort['tasks']:
        assert task['initial_state_indices'] == [0, 1, 2] and len(task['initial_states']) == 3
        assert sha(task['initial_states_file']) == task['initial_states_sha256']
        assert sha(task['bddl_file']) == task['bddl_sha256']
    print('HELDOUT_PREFLIGHT_PASS: 28 held-out tasks, 84 fixed initial states', flush=True)
    return cohort


if __name__ == '__main__':
    verify()
