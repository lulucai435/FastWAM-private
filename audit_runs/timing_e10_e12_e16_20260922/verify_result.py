"""Independently recheck saved timing samples, provenance and terminal status."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import recover

HERE = Path(__file__).resolve().parent
OUTPUT = Path('/data/ckpt/FastWAM/audits/20260922_timing_e10_e12_e16_v1')
SOURCE = Path('/data/code/FastWAM/audit_runs/future_prior_e12_pilot_20260921_v1/source_v2')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    job = json.loads(subprocess.check_output([
        '/root/.sco/bin/sco', '--profile', 'loop', 'acp', 'jobs', 'describe', 'pt-hs3hry77',
        '--workspace-name', 'share-space-01e', '--format', 'json'], env=env, text=True))
    assert job['state'] == 'SUCCEEDED'
    assert job['lme']['current_retries'] == job['lme']['max_retries'] == 0
    assert job['resource_pool']['name'] == 'computing-cluster-01e-02'
    assert job['scheduling']['quota_type'] == 'SPOT'
    assert job['roles'][0]['total_replicas'] == 1
    assert job['roles'][0]['resource_spec'][0]['limits']['nvidia.com/gpu'] == '1'
    assert job['mount'][0]['type'] == 'PV_AFS' and job['mount'][0]['subdir'] == '/L202500128'
    selected = {k: job[k] for k in ('name', 'state', 'create_time', 'start_time', 'complete_time',
                                  'update_time', 'roles', 'mount', 'resource_pool', 'scheduling', 'lme', 'fault_tolerance')}
    (HERE / 'JOB_STATUS.json').write_text(json.dumps(selected, indent=2) + '\n')
    raw = json.loads((OUTPUT / 'RESULT.json').read_text())
    summary = json.loads((HERE / 'SUMMARY.json').read_text())
    original = json.loads((HERE / 'RECOVERED.json').read_text())
    assert recover.recover() == original
    manifest = json.loads((HERE / 'frozen_v1/MANIFEST.json').read_text())
    for entry in manifest['files']:
        assert sha(HERE / 'frozen_v1' / entry['path']) == entry['sha256']
    assert raw['benchmark_sha256'] == sha(HERE / 'frozen_v1/benchmark.py')
    source = json.loads((SOURCE / 'SOURCE_MANIFEST.json').read_text())
    assert raw['source_sha256'] == source['content_sha256']
    assert source['content_sha256'] == hashlib.sha256(json.dumps(source['files'], sort_keys=True).encode()).hexdigest()
    for entry in source['files']:
        assert sha(SOURCE / entry['path']) == entry['sha256']
    assert raw['completed'] is True and len(raw['states']) == 4
    checks = []
    for row in raw['states']:
        expected = next(e for e in manifest['inputs'] if e['suite'] == row['suite'])
        assert row['sha256'] == expected['sha256'] == sha(Path(row['source']))
        assert sha(Path(row['source']).parent / 'episode.json') == expected['episode_sha256']
        assert row['logged_action_rmse'] == 0
        assert len(row['normal_plan_seconds']) == 10
        assert len(row['warmup_seconds']) == 3
        assert len(row['component_passes']) == len(row['probes']) == 5
        env_rows = row['environment']
        assert len(env_rows) == 6 and sum(e['warmup'] for e in env_rows) == 1
        assert all(len(e['step_seconds']) == 6 and not any(e['done']) for e in env_rows)
        for e in env_rows:
            assert np.isclose(e['two_actions_s'], sum(e['step_seconds'][:2]), rtol=0, atol=1e-12)
            assert np.isclose(e['six_actions_s'], sum(e['step_seconds']), rtol=0, atol=1e-12)
        for c in row['component_passes']:
            assert np.isclose(c['total_s'], sum(v for k, v in c.items() if k != 'total_s'), rtol=0, atol=1e-12)
        for field, values in {
            'plan': row['normal_plan_seconds'],
            'two_actions': [e['two_actions_s'] for e in env_rows if not e['warmup']],
            'six_actions': [e['six_actions_s'] for e in env_rows if not e['warmup']],
            'rgb_total': [e['rgb_total_s'] for e in row['probes']],
            'feature_total': [e['feature_total_s'] for e in row['probes']],
        }.items():
            measured = np.asarray(values)
            assert np.isfinite(measured).all() and (measured > 0).all()
            declared = summary['per_suite'][row['suite']][field]
            assert declared['n'] == len(values)
            actual = [measured.mean(), *np.percentile(measured, [50, 25, 75])]
            for key, value in zip(('mean_s', 'median_s', 'p25_s', 'p75_s'), actual):
                assert np.isclose(declared[key], value, rtol=0, atol=1e-12)
        checks.append(dict(suite=row['suite'], passed=True, normal_samples=10, probe_samples=5, env_samples=5))
    for field, numerator, denominator in [('plan_over_two_actions', 'plan', 'two_actions'),
                                          ('plan_over_six_actions', 'plan', 'six_actions'),
                                          ('rgb_probe_over_plan', 'rgb_total', 'plan'),
                                          ('feature_probe_over_plan', 'feature_total', 'plan')]:
        p = summary['pooled']
        assert np.isclose(p['ratios']['mean'][field], p[numerator]['mean_s'] / p[denominator]['mean_s'])
    for setting, row in summary['historical_comparison'].items():
        assert row['historical_normal_model_seconds'] is None
        assert row['historical_environment_seconds'] is None
        assert row['historical_normal_rollout_seconds'] is None
        estimated = sum(e['planner_calls'] * summary['per_suite'][e['key'][0]]['plan']['mean_s']
                        for e in original['settings'][setting]['episode_inventory'])
        assert np.isclose(estimated, row['benchmark_estimated_planning_seconds'], rtol=0, atol=1e-10)
    report = dict(passed=True, job='pt-hs3hry77', terminal_status='SUCCEEDED', retries=0,
                  raw_result_sha256=sha(OUTPUT / 'RESULT.json'), summary_sha256=sha(HERE / 'SUMMARY.json'),
                  source_files_verified=len(source['files']), inputs_verified=4, historical_episodes_verified=108,
                  states=checks, historical_measured_times_available=False,
                  log_limitation='Completed-job log stream expired (403 Pod Info Expired); no live logs recovered. Raw samples, hashes and platform completion checked instead.')
    (HERE / 'RESULT_RECHECK.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
