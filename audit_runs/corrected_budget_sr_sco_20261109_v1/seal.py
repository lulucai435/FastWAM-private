"""Freeze an isolated SCO replica with identical scientific inputs."""
import ast
import subprocess
from pathlib import Path
from run_common import ROOT, METHODS, read, write, sha, fixed_schedule, schedule_metadata, canonical_pair, episode_path


def main():
    assert not (ROOT/'MANIFEST.json').exists(), 'Already sealed'
    local = ROOT.parent/'corrected_budget_sr_20261109_v1'
    previous = read(local/'MANIFEST.json')['files']
    pins = {}
    def pin(path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        assert expected is None or actual == expected, str(path)
        assert str(path) not in pins or pins[str(path)] == actual
        pins[str(path)] = actual
    for filename, digest in previous.items():
        path = Path(filename)
        # Local execution code is copied below. The local host graphics overlay
        # must not be used on a different driver in the SCO worker.
        if path.is_relative_to(local) or 'nvidia_graphics_580_95_05_local_v1' in str(path):
            continue
        pin(path, digest)
    pin(local/'MANIFEST.json')
    prep = read(ROOT/'PREPARATION.json')
    assert sha(local/'MANIFEST.json') == prep['local_manifest_sha256']
    for filename, digest in prep['copied_input_hashes'].items():
        pin(ROOT/filename, digest)
    protocol, original = read(ROOT/'PROTOCOL.json'), read(local/'PROTOCOL.json')
    fields = ('tasks','methods','comparison_methods','episodes_per_task_method','episode_ids',
        'expected_rollouts','reused_control_records','shards','shard_tasks','condition',
        'instruction_type','seed','H','N','replan_steps','sigma_shift','action_calls',
        'candidate_source','candidate_source_sha256','task_method_timeout_seconds',
        'max_running_seconds','automatic_platform_retries')
    assert all(protocol[k] == original[k] for k in fields)
    assert [schedule_metadata(m)['layer_calls'] for m in METHODS] == [124,97]
    for m in METHODS:
        assert 300 - sum(map(sum, fixed_schedule(m))) == schedule_metadata(m)['layer_calls']
        for task in protocol['tasks']:
            for i in range(10):
                canonical_pair(task,i)
                assert episode_path(task,m,i).is_relative_to(ROOT)
                assert not episode_path(task,m,i).exists()
    assert sha(ROOT/'robotwin_root/script/eval_policy.py') == sha(local/'robotwin_root/script/eval_policy.py')
    for path in ROOT.glob('*.py'):
        ast.parse(path.read_text())
    subprocess.run(['bash','-n',str(ROOT/'worker.sh')],check=True)
    worker = (ROOT/'worker.sh').read_text()
    assert str(local) not in worker and 'nvidia_graphics_580_95_05_local_v1' not in worker
    assert 'TORCH_EXTENSIONS_DIR="$ROLLOUT_ROOT/cache/torch_extensions"' in worker
    write(ROOT/'LOCAL_VALIDATION.json', dict(passed=True, identical_scientific_protocol_fields=list(fields),
        identical_adapter_and_evaluator=True, canonical_scenes=120, new_rollouts=240,
        outputs_and_caches_isolated=True, container_graphics='Use SCO host-matched libraries injected with NVIDIA_DRIVER_CAPABILITIES=all',
        historical_controls='Same audited240 records; validate runtime/video hashes on load',
        scoring_gates='Canonical scene hashes and same-mask eager/compiled actual counts before first action'))
    for pattern in ('*.py','*.sh','*.json','robotwin_root/script/*','jobs/RESOURCE_TEMPLATE.json','jobs/0/plan.json'):
        for path in ROOT.glob(pattern):
            if path.is_file():
                pin(path)
    write(ROOT/'MANIFEST.json', dict(files=pins, source_equivalence_manifest=str(local/'MANIFEST.json'),
        expected_new_rollouts=240, reused_control_records=240, max_workers=1,
        outputs_isolated_from_local=True, verification_scope='Same scientific code/config/scenes; SCO-specific driver environment and isolated output/compiler caches.'))
    print('SEALED_SCO',len(pins),'files; same120scenes;240newrollouts',flush=True)


if __name__ == '__main__':
    main()
