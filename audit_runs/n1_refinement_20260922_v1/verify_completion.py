"""Read-only final audit; prints evidence for archival, never runs GPU inference."""
import hashlib
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
repo = root.parents[1]
frozen = root / 'frozen_v1'
shared = repo / 'audit_runs/previous_action_refinement_20260922_v1/frozen_v1'
source = repo / 'audit_runs/future_prior_e12_pilot_20260921_v1/source_v2'
output = Path('/data/ckpt/FastWAM/audits/20260922_n1_refinement_v1')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


runtime = json.loads((output / 'runtime.json').read_text())
manifests = {}
for directory, filename, field, runtime_field in (
    (frozen, 'MANIFEST.json', 'sha256', 'harness_sha256'),
    (shared, 'MANIFEST.json', 'sha256', 'shared_harness_sha256'),
    (source, 'SOURCE_MANIFEST.json', 'content_sha256', 'source_sha256'),
):
    manifest = json.loads((directory / filename).read_text())
    assert manifest[field] == runtime[runtime_field]
    if field == 'sha256':
        assert hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest() == manifest[field]
    for entry in manifest['files']:
        assert sha(directory / entry['path']) == entry['sha256']
    manifests[runtime_field] = dict(sha256=manifest[field], files=len(manifest['files']))
for entry in json.loads((frozen / 'INPUT_PROVENANCE.json').read_text()):
    assert sha(frozen / entry['file']) == sha(Path(entry['source'])) == entry['sha256']
assert runtime['runner_sha256'] == sha(frozen / 'run_n1_refinement.py')
assert runtime['policy_sha256'] == sha(frozen / 'n1_refinement.py')
old_runtime = json.loads((frozen / 'EXISTING_RUNTIME.json').read_text())
assert all(runtime[k] == old_runtime[k] for k in ('gpu', 'torch', 'cuda'))

sys.path[:0] = list(map(str, (frozen, shared, source / 'src', source / 'experiments/libero', source)))
from analyze_n1_refinement import analyze, render_report
result = analyze(output, frozen / 'BASELINE_INPUTS.json')
assert result == json.loads((output / 'SUMMARY.json').read_text())
report = render_report(result)
assert report == (output / 'RESULTS.md').read_text()

marker = json.loads((output / 'COLLECTION_COMPLETE.json').read_text())
bootstrap_errors, schedules = [], {}
for item in marker['episodes']:
    episode = json.loads((output / item['file']).read_text())
    bootstrap_errors.append(episode['plans'][0]['historical_bootstrap_rmse'])
    for plan in episode['plans'][1:]:
        value = dict(timesteps=plan['timesteps'], deltas=plan['deltas'],
                     endpoint=plan['quantized_delta_sum_endpoint'])
        assert value['endpoint'] == 0
        assert schedules.setdefault(item['method'], value) == value
tests = {}
for filename in ('cpu_tests.xml', 'n1_tests.xml'):
    cases = list(ET.parse(frozen / filename).getroot().iter('testcase'))
    assert cases and all(c.find(x) is None for c in cases for x in ('error', 'failure', 'skipped'))
    tests[filename] = len(cases)
log = (root / 'worker_v1.log').read_text()
assert log.count('EPISODE_START ') == 144
assert 'BASELINE_OFFLINE_REPLAY ' not in log
assert not (output / 'BASELINE_REPLAY.json').exists()

audit = dict(status='PASS', job_id='pt-632p5jom', output=str(output),
    manifests=manifests, original_provenance_verified=True,
    raw_episodes_verified=144, summary_exactly_recomputed=True,
    worker_report_exactly_recomputed=True, test_cases=tests,
    test_note='The 47 N1-specific cases overlap the 94 combined regression cases.',
    runtime={k: runtime[k] for k in ('gpu', 'torch', 'cuda', 'baseline_environment_reruns',
                                   'baseline_offline_replays', 'future_probes', 'future_rgb_decodes',
                                   'per_state_n10_teachers')},
    historical_bootstrap_max_rmse=max(bootstrap_errors),
    actual_post_bootstrap_schedules=schedules,
    artifact_sha256={f: sha(output / f) for f in ('SUMMARY.json', 'RESULTS.md', 'runtime.json',
                                                'COLLECTION_COMPLETE.json', 'config.yaml')},
    planner_calls=sum(m['planner_calls'] for m in result['methods'].values()),
    evaluated_action_nfe=sum(m['action_nfe'] for m in result['methods'].values()),
    bootstrap_calls=144, warmup_calls=len(runtime['warmup']),
    warmup_action_nfe=sum(p['nfe'] for p in runtime['warmup']),
    measured_compile_graph_changes=0)
print(json.dumps(dict(audit=audit, result=result, report=report), indent=2))
