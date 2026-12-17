"""CPU-only preparation: verify and reuse inputs/timing, never submit a job."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parent
OLD = AUDITS / 'one_pass_future_kv_20260924_v1'
RAW = Path('/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1')
BASE = AUDITS / 'previous_action_refinement_20260922_v1/frozen_v1/BASELINE_INPUTS.json'
SUITES = ('libero_10', 'libero_goal', 'libero_object', 'libero_spatial')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    verified = json.loads((OLD / 'COLLECTION_VERIFIED.json').read_text())
    raw_path = RAW / 'RUN_RESULT.json'
    assert sha(raw_path) == verified['result_sha256']
    raw = json.loads(raw_path.read_text())
    manifest = json.loads((OLD / 'source_v1/SOURCE_MANIFEST.json').read_text())
    content_sha = hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest()
    assert content_sha == manifest['content_sha256'] == verified['source_content_sha256']
    for row in manifest['files']:
        assert sha(OLD / 'source_v1' / row['path']) == row['sha256'], row['path']
    baseline = json.loads(BASE.read_text())
    expected = {(s, t, e) for s in SUITES for t in range(3) for e in range(3)}
    assert len(baseline['episodes']) == 36
    assert {(e['suite'], e['task'], e['episode']) for e in baseline['episodes']} == expected
    episodes = [{k: e[k] for k in ('suite', 'task', 'episode', 'initial_state', 'instruction')}
                for e in baseline['episodes']]
    assert all(np.isfinite(e['initial_state']).all() for e in episodes)
    save('MATCHED_INPUTS.json', dict(source=str(BASE), source_sha256=sha(BASE),
                                   episodes=episodes, episodes_per_method=36,
                                   note='Both methods rerun; historical successes are not the new baseline.'))
    samples = [[], []]
    state_rows = []
    rmse = []
    assert raw['gpu'] == 'NVIDIA H100 80GB HBM3'
    assert len(raw['states']) == 4
    for state in raw['states']:
        mode = next(m for m in state['modes'] if m['compiled'])
        timing = mode['timing']
        assert timing['passed'] and timing['compile_graphs_delta'] == 0
        assert timing['warmup_pairs'] == 5 and timing['measured_pairs'] == 30
        row = dict(state=state['key'])
        for i, path in enumerate(('current_only', 'joint')):
            values = timing[path]['samples_ms']
            assert len(values) == 30 and all(np.isfinite(v) and v > 0 for v in values)
            mean = float(np.mean(values))
            assert abs(mean - timing[path]['mean_ms']) < 1e-10
            samples[i].extend(values)
            row[path + '_ms'] = mean
        state_rows.append(row)
        rmse.append(mode['seeds'][0]['action']['rmse'])
    ca, cc = [float(np.mean(x)) for x in samples]
    result = dict(source=str(raw_path), source_sha256=sha(raw_path),
                  production_source_sha256=content_sha, gpu=raw['gpu'],
                  torch=raw['torch'], cuda=raw['cuda'], checkpoint_sha256=raw['checkpoint_sha256'],
                  stats_sha256=raw['stats_sha256'], mode='compiled BF16, production precision path',
                  current_slots=1, joint_slots=3, samples_per_path=len(samples[0]),
                  warmup_pairs_per_state=5, states=state_rows,
                  current_ms=ca, joint_ms=cc, ratio=cc/ca, relative_overhead=(cc-ca)/ca,
                  additional_ms=cc-ca,
                  definition='Prepared Video-DiT transformer prefill core; excludes VAE/text/preparation, '
                             'cache copying/export, video output head, and Action-DiT.',
                  historical_action_rmse=dict(n=4, samples=rmse, mean=float(np.mean(rmse)),
                                             median=float(np.median(rmse)), min=min(rmse), max=max(rmse),
                                             scope='Four frozen states, seed 71; NOT a rollout-state distribution.'))
    save('TIMING_REUSED.json', result)
    save('PREPARATION_VERIFIED.json', dict(prepared=True, submitted=False, gpu_executed=False,
         source_files_verified=len(manifest['files']), source_sha256=content_sha,
         matched_inputs_sha256=sha(HERE / 'MATCHED_INPUTS.json'),
         timing_sha256=sha(HERE / 'TIMING_REUSED.json'),
         pending=['execution horizon confirmation', 'exact-target GPU authorization',
                  'rollout harness implementation and tests', '72 complete episodes', 'final report']))
    print(json.dumps({k: result[k] for k in ('current_ms', 'joint_ms', 'ratio', 'relative_overhead')}, indent=2))


if __name__ == '__main__':
    main()
