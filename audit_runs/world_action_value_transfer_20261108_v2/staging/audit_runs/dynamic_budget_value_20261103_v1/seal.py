"""Seal model/runtime dependencies, causal features, selectors and source inputs."""
from pathlib import Path
from experiment_io import ROOT, read, sha, write


def verify():
    pins = read(ROOT / 'MANIFEST.json')['files']
    for filename, expected in pins.items():
        assert sha(filename) == expected, filename
    print('MANIFEST_VERIFIED', len(pins), flush=True)


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    required = ('collect.py', 'runtime_features.py', 'budget_selectors.py', 'evaluate.py',
        'worker.sh', 'submit.py', 'pipeline.py', 'SCHEDULES.json', 'COHORT.json', 'INPUT_SOURCE_PINS.json',
        'TASK_IDENTITY_AUDIT.json', 'PROTOCOL.json', 'LOCAL_VALIDATION.json', 'LOCAL_TESTS.log',
        'jobs/plan.json', 'jobs/RESOURCE_TEMPLATE.json')
    for name in required:
        assert (ROOT / name).is_file(), name
    assert read(ROOT / 'LOCAL_VALIDATION.json')['passed']
    pins = {}

    def pin(path, expected=None):
        filename = str(Path(path).resolve())
        if filename in pins:
            assert expected is None or pins[filename] == expected, filename
            return
        actual = sha(filename)
        assert expected is None or actual == expected, filename
        pins[filename] = actual

    previous = ROOT.parent / 'acs_allocation_20261101_v1/MANIFEST.json'
    pin(previous)
    for filename, expected in read(previous)['files'].items():
        pin(filename, expected)
    for filename in (previous.parent / 'collect.py',
                     ROOT.parent / 'global_dynamic_cache_20261025_v1/online_runtime.py'):
        pin(filename)
    sources = read(ROOT / 'INPUT_SOURCE_PINS.json')
    sources = sources.get('source_pins', sources.get('files', sources))
    for filename, expected in sources.items():
        pin(filename, expected)
    for filename, expected in read(ROOT / 'TASK_IDENTITY_AUDIT.json')['source_pins'].items():
        pin(filename, expected)
    for filename, expected in read(ROOT / 'SCHEDULES.json')['provenance']['files'].items():
        pin(filename, expected)
    for row in read(ROOT / 'COHORT.json')['rows']:
        pin(row['file'], row['observation_sha256'])
        if row.get('archive_dir'):
            folder = Path(row['archive_dir'])
            pin(folder / 'COMPLETE.json')
            for filename, expected in read(folder / 'COMPLETE.json')['files'].items():
                pin(folder / filename, expected)
    for pattern in ('*.py', '*.sh', '*.json', 'LOCAL_TESTS.log', 'inputs/**/*',
                    'jobs/plan.json', 'jobs/RESOURCE_TEMPLATE.json'):
        for path in ROOT.glob(pattern):
            if path.is_file():
                pin(path)
    write(ROOT / 'MANIFEST.json', dict(files=pins,
        scope='Frozen-model dynamic-budget value screen with development-only fitting and held-out task families.',
        phases='Development actions/features -> freeze fit -> heldout decisions/suffixes -> evaluation.',
        timing='Only diagnostic eager timings; no compiled speedup or SR claim.'))
    print('SEALED', len(pins), 'files', flush=True)


if __name__ == '__main__':
    main()
