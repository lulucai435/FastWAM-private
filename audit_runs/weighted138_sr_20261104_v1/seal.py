"""Pin source, both scenes, all selected baseline evidence, and exact job plans."""
from pathlib import Path
from run_common import ROOT, HISTORICAL, SCHEDULE_SOURCE, read, write, sha


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    required = ('run_common.py', 'sr_adapter.py', 'gpu_preflight.py', 'run_shard.py', 'worker.sh',
        'analyze.py', 'submit.py', 'monitor.py', 'prepare.py', 'PROTOCOL.json', 'CANONICAL_SCENES.json',
        'SCHEDULES.json', 'BASELINE_REUSE_AUDIT.json', 'LOCAL_VALIDATION.json', 'LOCAL_TESTS.log',
        'robotwin_root/script/eval_policy.py', 'jobs/RESOURCE_TEMPLATE.json')
    for name in required:
        assert (ROOT / name).is_file(), name
    assert read(ROOT / 'LOCAL_VALIDATION.json')['passed']
    assert read(ROOT / 'BASELINE_REUSE_AUDIT.json')['passed']
    pins, visited = {}, set()

    def pin(path, expected=None):
        path = Path(path).resolve()
        filename = str(path)
        if filename in pins:
            assert expected is None or pins[filename] == expected, filename
            return
        actual = sha(path)
        assert expected is None or expected == actual, filename
        pins[filename] = actual

    def merge(path):
        path = Path(path).resolve()
        if str(path) in visited:
            return
        visited.add(str(path))
        pin(path)
        data = read(path)
        for filename, digest in data['files'].items():
            filename = Path(filename)
            pin(filename if filename.is_absolute() else path.parent / filename, digest)
        for dependency in data.get('dependency_manifests', []):
            merge(dependency)

    merge(HISTORICAL / 'MANIFEST.json')
    merge(SCHEDULE_SOURCE.parent / 'MANIFEST.json')
    for name in ('BASELINE_REUSE_AUDIT.json', 'CANONICAL_SCENES.json'):
        evidence = read(ROOT / name)
        for filename, digest in evidence.get('source_pins', evidence.get('files', {})).items():
            pin(filename, digest)
    for pattern in ('*.py', '*.sh', '*.json', 'LOCAL_TESTS.log', 'jobs/*/plan.json',
                    'jobs/RESOURCE_TEMPLATE.json', 'robotwin_root/script/*'):
        for path in ROOT.glob(pattern):
            if path.is_file():
                pin(path)
    write(ROOT / 'MANIFEST.json', dict(files=pins, dependency_manifests=[],
        flattened_dependency_manifests=sorted(visited), expected_new_rollouts=120,
        reused_control_records=240, max_workers=3, max_running_seconds_per_worker=21600,
        code_and_scenes_frozen=True, automatic_platform_retries=0))
    print('SEALED', len(pins), 'files', flush=True)


if __name__ == '__main__':
    main()
