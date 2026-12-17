"""Seal runtime source, schedules, inputs, and archived reproduction references."""
from prepare import ROOT, SOURCE, read, sha, dump


def verify():
    for name, digest in read(ROOT / 'MANIFEST.json')['files'].items():
        assert sha(name) == digest, name


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    for required in ('collect.py', 'analyze.py', 'schedules.py', 'prepare.py', 'submit.py',
                     'worker.sh', 'COHORT.json', 'SCHEDULES.json', 'PROTOCOL.json',
                     'LOCAL_VALIDATION.json', 'jobs/plan.json', 'jobs/RESOURCE_TEMPLATE.json'):
        assert (ROOT / required).is_file(), f'Missing required artifact: {required}'
    assert read(ROOT / 'LOCAL_VALIDATION.json')['passed']
    pins = {}

    def pin(path, expected=None):
        actual = sha(path)
        assert expected is None or actual == expected, str(path)
        assert str(path) not in pins or pins[str(path)] == actual
        pins[str(path)] = actual

    base = ROOT.parent / 'action_residual_acs_20261019_v1'
    for manifest in ('source_manifest.json', 'experiment_manifest.json'):
        pin(base / manifest)
        for name, digest in read(base / manifest)['files'].items():
            pin(base / name, digest)
    for name in ('BASE_EXECUTION_MANIFEST.json', 'INPUTS.json', 'model_io.py', 'runtime.py', 'protocol.py', 'legacy_runtime.py'):
        pin(base / name)
    pin(ROOT.parent / 'video_refresh_20261021_v1/video_policy.py')
    pin(SOURCE / 'MANIFEST.json')
    pin(SOURCE / 'SCHEDULES_normal.json')
    for name, digest in read(ROOT / 'COHORT.json')['source_pins'].items():
        pin(name, digest)
    for row in read(ROOT / 'COHORT.json')['rows']:
        pin(row['file'], row['observation_sha256'])
        folder = __import__('pathlib').Path(row['archive_dir'])
        pin(folder / 'COMPLETE.json')
        for name, digest in read(folder / 'COMPLETE.json')['files'].items():
            pin(folder / name, digest)
    # The full schedule provenance is retained as metadata; pin its source files too.
    bank = read(ROOT / 'SCHEDULES.json')
    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(key, str) and key.startswith('/') and isinstance(item, str) and len(item) == 64:
                    pin(key, item)
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(bank.get('provenance', {}))
    for pattern in ('*.py', '*.sh', '*.json', 'jobs/plan.json', 'jobs/RESOURCE_TEMPLATE.json'):
        for path in ROOT.glob(pattern):
            pin(path)
    dump(ROOT / 'MANIFEST.json', dict(files=pins, scope='Frozen exploratory cache-cliff diagnostic'))
    verify()
    print('SEALED', len(pins), 'files')


if __name__ == '__main__':
    main()
