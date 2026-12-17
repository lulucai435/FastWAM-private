"""Prepare only the v1 probe's previously exposed eight-state cohort and read-only inventory."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
PREVIOUS = AUDITS / 'world_action_value_probe_20261107_v1'
BASE = AUDITS / 'action_residual_acs_20261019_v1'
DESIGN = AUDITS / 'world_action_value_pipeline_20261107_v1'
SCO = '/root/.sco/runtimes/20260730/v2.0.1/v1/linux/amd64/sco'
PROFILE = 'loop'
EXPECTED_IDS = (0, 6, 12, 18, 24, 30, 36, 42)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def readonly(args):
    assert args[:3] in (['acp', 'jobs', 'describe'], ['acp', 'jobs', 'list'],
                        ['acp', 'jobs', 'create'], ['aec2', 'clusters', 'list-workerspec'],
                        ['aec2', 'clusters', 'usage'], ['aec2', 'clusters', 'describe'])
    if args[:3] == ['acp', 'jobs', 'create']:
        assert args == ['acp', 'jobs', 'create', '--help'], 'Preparation cannot create jobs'
    environment = {k: v for k, v in os.environ.items()
                   if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    result = subprocess.run([SCO, '--profile', PROFILE, *args], env=environment,
                            capture_output=True, text=True, timeout=60, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return result.stdout


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed; do not prepare again'
    # A v1 cohort/input copy may be staged before live resource inspection. Verify hashes before reuse.
    previous = read(PREVIOUS / 'plan.json')
    job = json.loads(readonly(['acp', 'jobs', 'describe', 'pt-m06npssa',
                              '--workspace-name', previous['workspace']]))
    role = job['roles'][0]
    resource = role['resource_spec'][0]
    assert job['state'] == 'SUCCEEDED' and job['workspace_name'] == previous['workspace']
    assert job['resource_pool']['name'] == previous['pool']
    assert role['image_path'] == previous['image'] and resource['name'] == previous['spec']
    assert role['total_replicas'] == 1 and resource['requests']['nvidia.com/gpu'] == '1'
    assert resource['requests']['cpu'] == '8' and resource['requests']['memory'] == '128'
    fields = ('mount_path', 'subdir', 'type', 'id')
    assert {tuple(m[k] for k in fields) for m in job['mount']} == {
        tuple(m[k] for k in fields) for m in previous['resolved_mounts']}
    inventory = ROOT / 'resource_inventory'
    inventory.mkdir(exist_ok=True)
    dump(inventory / 'prior_job_described.json', job)
    spec_text = readonly(['aec2', 'clusters', 'list-workerspec', '--workspace-name', previous['workspace'],
                          '--aec2-name', previous['pool']])
    assert previous['spec'] in spec_text
    (inventory / 'worker_specs.txt').write_text(spec_text)
    (inventory / 'pool_usage.txt').write_text(readonly(['aec2', 'clusters', 'usage', '--name', previous['pool']]))
    pool = json.loads(readonly(['aec2', 'clusters', 'describe', '--name', previous['pool']]))
    assert pool['state'] == 'ACTIVE' and pool['zone'] == 'cn-sh-01e'
    dump(inventory / 'pool_described.json', pool)
    help_text = readonly(['acp', 'jobs', 'create', '--help'])
    for flag in ('--storage-mount', '--worker-spec', '--worker-nodes', '--retry-times', '--quota-type'):
        assert flag in help_text, flag
    (inventory / 'create_help.txt').write_text(help_text)
    dump(inventory / 'SUMMARY.json', dict(profile=PROFILE, hostname=socket.gethostname(),
        recorded_utc=datetime.now(timezone.utc).isoformat(), route='Inside cluster; per-command proxy variables removed',
        workspace=job['workspace_name'], pool=previous['pool'], spec=previous['spec'],
        gpu_count=1, cpu=8, memory_gib=128, actual_gpu_model='Verify H100 at worker start, not inferred from spec label',
        image=role['image_path'], image_access_evidence='Same image used by described successful job pt-m06npssa',
        mount=job['mount'], member_and_workspace_quota='Not exposed by these installed read-only commands; pool usage recorded separately',
        no_resource_created=True))

    cohort = read(PREVIOUS / 'COHORT.json')
    assert cohort['development_only'] and not cohort['new_blind_test']
    assert tuple(row['id'] for row in cohort['states']) == EXPECTED_IDS
    states = []
    inputs = ROOT / 'inputs'
    inputs.mkdir(exist_ok=True)
    for row in cohort['states']:
        state = dict(row)
        assert state['split'] == 'train' and state['previously_used_in_acceleration_development']
        original = Path(state['file'])
        assert original.parent == PREVIOUS / 'inputs' and original.is_file()
        assert sha(original) == state['observation_sha256'], original
        target = inputs / original.name
        if target.exists():
            assert sha(target) == state['observation_sha256'], target
        else:
            shutil.copyfile(original, target)
        assert sha(target) == state['observation_sha256']
        state.update(previous_screen_file=str(original), file=str(target),
                     evaluation_role='exposed_development_probe_numerical_and_latency_smoke')
        states.append(state)
    assert len(states) == len({row['task_name'] for row in states}) == 8
    dump(ROOT / 'COHORT.json', dict(states=states, selection="Exactly reuse v1 probe's frozen eight-state cohort; no label-based re-selection",
        development_only=True, new_blind_test=False,
        source_sha256={str(PREVIOUS / 'COHORT.json'): sha(PREVIOUS / 'COHORT.json')},
        historical_test_note='Some records retain old source_split=test provenance. They were subsequently exposed and are train/development here; no new or still-held-out test data is opened.'))
    source_schedule = PREVIOUS / 'SCHEDULES.json'
    schedules = read(source_schedule)
    arms = [row for row in schedules['arms'] if row['name'] in ('global50', 'exchange1')]
    assert {row['name']: row['calls'] for row in arms} == {'global50': 165, 'exchange1': 138}
    for arm in arms:
        mask = arm['mask']
        assert len(mask) == 10 and all(len(row) == 30 for row in mask)
        assert not any(mask[0]) and not any(mask[1][:3])
        assert sum(not value for row in mask for value in row) == arm['calls']
    dump(ROOT / 'SCHEDULES.json', dict(arms=arms, source=str(source_schedule), source_sha256=sha(source_schedule),
        new_schedules_fitted=False, calls_include_shared_prefix=True))
    assets = read(BASE / 'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    for name in ('checkpoint', 'stats'):
        assert Path(assets[name]).is_file() and Path(assets[name]).stat().st_size > 0
    assert sha(assets['stats']) == assets['stats_sha']
    dump(ROOT / 'MODEL_IDENTITY.json', dict(source=str(BASE / 'BASE_EXECUTION_MANIFEST.json'),
        source_sha256=sha(BASE / 'BASE_EXECUTION_MANIFEST.json'), assets=assets,
        checkpoint_size=Path(assets['checkpoint']).stat().st_size,
        checkpoint_digest_scope='Expected digest pinned here; model_io.load_model verifies full checkpoint digest again in worker before load',
        source_manifest_sha256=sha(BASE / 'source_manifest.json'),
        experiment_manifest_sha256=sha(BASE / 'experiment_manifest.json'),
        native_frozen_source=str(BASE / 'source'), action_horizon=32, executed_horizon=8,
        num_inference_steps=10, sigma_shift=5.0, dtype='bfloat16'))
    protocol = dict(schema_version=1, objective='Eight-state observational world-action value probe correctness and net-cost smoke',
        scope='Frozen exposed development states; no predictor fitting, simulator SR, new tasks or held-out test',
        candidate_bank={'low': 'exchange1', 'high': 'global50'},
        expected_calls={'exchange1': 138, 'global50': 165, 'full': 300}, prefix_calls=33,
        continuation='step1/layer3; shared identical compiled main_prefix executes exactly once; mask suffixes are not nested',
        execution_split=dict(main_prefix='One identical compiled callable and identical outputs for probe-off/probe-on paths', probe='Run probe in a separate callable/graph after shared main_prefix; it must not alter the compiled main graph or main-prefix outputs', failure_basis='v1 compiled probe on/off differed despite repeatable branches; isolate probe graph rather than widening the exact gate'),
        probe=dict(sites=[[0, 2], [1, 2]], executed_queries=8, action_keys=32,
            extra_action_only_attention_calls=2, extra_output_projections=1,
            extra_full_block_calls=0, world_reads='reuse existing native joint output',
            production_path='Native masked mixed attention unchanged',
            fp32_weight_copy='Cache layer2 Wo FP32 once at initialization and count resident bytes',
            scalar='RMS(G1 * linear_no_bias(Ihat1-Ihat0, Wo)) / max(RMS(r1), fixed diagnostic floor)',
            no_trained_threshold='This smoke may log raw numerator/denominator; no validation or test-derived learned budget threshold'),
        numeric_gate=dict(rmse32_max=.02, max_abs_max=.25,
            scope='Inherited eager/compiled floor applies to backend comparisons only; at fixed budget probe on/off must be bitwise exact on the same backend'),
        timing=dict(rounds=7, warmup=2, action_repeats=3, arm_order='Seeded interleaving; record actual order',
            action='Compiled/captured prefix plus selected suffix, including probe and dispatch when present',
            whole='Decoded CPU observation staging through native upstream and CPU action return',
            excludes='NPZ disk decoding, model load, compilation, initial capture, simulator', upstream_compiled=False),
        checks=['Fixed low/high probe off/on action and cache identity', '33-call shared prefix and actual suffix counts',
            'A-B-A replay and request-local probe reset', 'No graph output alias after replay',
            'FP32 reference versus BF16 deployment signal reported separately', 'No new graph capture during timing',
            'No full reference or candidate suffix output in selector input'],
        quality=dict(reference='Same state/noise/backend full only offline if diagnostic runner requests it',
                     primary='Noninterference and measured overhead, not SR or predictive validity'),
        resource=dict(gpus=1, workers=1, cpu=8, memory_gib=128, max_running_seconds=7200, platform_retries=0),
        cost_gate='Probe+reduction+single host dispatch must fit actual same-device saved suffix time; 150 vs165 calls saves only9.09% block calls, not whole latency',
        design_sources={str(DESIGN / name): sha(DESIGN / name) for name in ('PIPELINE.json', 'SIGNAL_DESIGN.json', 'RUNTIME_DESIGN.json')})
    dump(ROOT / 'PROTOCOL.json', protocol)
    plan = dict(previous)
    plan.update(name='fastwam-world-action-value-probe-20261108-v2',
        command=f'timeout --signal=TERM --kill-after=60s 7200 bash {ROOT}/worker.sh attempt1',
        max_running_seconds=7200, retries=0, scope=protocol['scope'],
        authorization='This is the v2 correction run for the previously authorized eight-state development smoke; root agent may create exactly one job only after review and sealing, with the exact probe on/off gate retained.',
        output_root=str(ROOT / 'attempts' / 'attempt1'), log_root=str(ROOT / 'jobs' / 'attempt1'),
        resource_inventory=str(inventory / 'SUMMARY.json'))
    dump(ROOT / 'plan.json', plan)
    print('PREPARED 8 exposed development states; exchange138/global50; 1 GPU; no create')


if __name__ == '__main__':
    main()
