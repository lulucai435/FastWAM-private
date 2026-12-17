"""Pin all executed sources, weights, input provenance, schedules and controls."""
from pathlib import Path
from experiment_io import ROOT, read, sha, write


def verify():
    pins = read(ROOT / 'MANIFEST.json')['files']
    for filename, expected in pins.items():
        assert sha(filename) == expected, filename
    print('MANIFEST_VERIFIED', len(pins), flush=True)


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    needed = ('collect.py', 'runtime_controls.py', 'analyze.py', 'worker.sh', 'submit.py',
              'SCHEDULES.json', 'COHORT.json', 'INPUT_SOURCE_PINS.json', 'PROTOCOL.json',
              'LOCAL_VALIDATION.json', 'LOCAL_TESTS.log', 'jobs/plan.json', 'jobs/RESOURCE_TEMPLATE.json')
    for name in needed:
        assert (ROOT / name).is_file(), name
    assert read(ROOT / 'LOCAL_VALIDATION.json')['passed']
    pins = {}

    def pin(path, expected=None):
        path = str(Path(path).resolve())
        if path in pins:
            assert expected is None or pins[path] == expected, path
            return
        actual = sha(path)
        assert expected is None or actual == expected, path
        pins[path] = actual

    previous = ROOT.parent / 'cache_cliff_20261029_v1/MANIFEST.json'
    pin(previous)
    for filename, expected in read(previous)['files'].items():
        pin(filename, expected)
    # The imported prior collector must be checked too (it was self-pinned).
    pin(previous.parent / 'collect.py')
    sources = read(ROOT / 'INPUT_SOURCE_PINS.json')
    if 'files' in sources:
        sources = sources['files']
    elif 'source_pins' in sources:
        sources = sources['source_pins']
    for filename, expected in sources.items():
        pin(filename, expected)
    for filename, expected in read(ROOT / 'SCHEDULES.json')['provenance']['files'].items():
        pin(filename, expected)
    for row in read(ROOT / 'COHORT.json')['rows']:
        pin(row['file'], row['observation_sha256'])
        if row.get('archive_dir'):
            directory = Path(row['archive_dir'])
            pin(directory / 'COMPLETE.json')
            for filename, expected in read(directory / 'COMPLETE.json')['files'].items():
                pin(directory / filename, expected)
    for pattern in ('*.py', '*.sh', '*.json', 'LOCAL_TESTS.log', 'inputs/*', 'jobs/plan.json', 'jobs/RESOURCE_TEMPLATE.json'):
        for path in ROOT.glob(pattern):
            if path.is_file():
                pin(path)
    write(ROOT / 'MANIFEST.json', dict(files=pins,
        scope='Frozen small offline allocation screen; proxy optimality and action RMSE are distinct.',
        source='Original sealed model/runtime plus versioned collector and float32-delta controls.'))
    print('SEALED', len(pins), 'files', flush=True)


if __name__ == '__main__':
    main()
