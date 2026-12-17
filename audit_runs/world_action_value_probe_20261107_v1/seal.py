"""Seal per-run AFS code, frozen imported source, inputs and model provenance."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify():
    """Public zero-argument worker preflight used by run_experiment.py."""
    manifest = read(ROOT / 'MANIFEST.json')
    for name, digest in manifest['files'].items():
        assert sha(name) == digest, name
    print('MANIFEST_VERIFIED', len(manifest['files']), flush=True)
    return sha(ROOT / 'MANIFEST.json')


def main(check=False):
    target = ROOT / 'MANIFEST.json'
    if check:
        verify()
        return
    assert not target.exists(), 'Never reseal a submitted run'
    required = ('prepare.py', 'seal.py', 'submit.py', 'worker.sh', 'run_experiment.py', 'probe_runtime.py',
                'COHORT.json', 'SCHEDULES.json', 'MODEL_IDENTITY.json', 'PROTOCOL.json', 'plan.json')
    files = {str(ROOT / name): sha(ROOT / name) for name in required}
    # Include companion tests/report helpers if present; avoid mutable worker results.
    for pattern in ('*.py', 'LOCAL_TESTS*', 'inputs/*.npz', 'resource_inventory/*'):
        for path in ROOT.glob(pattern):
            if path.is_file():
                files[str(path)] = sha(path)
    for name in ('source_manifest.json', 'experiment_manifest.json', 'BASE_EXECUTION_MANIFEST.json',
                 'INPUTS.json', 'model_io.py', 'protocol.py', 'legacy_runtime.py', 'runtime.py'):
        files[str(BASE / name)] = sha(BASE / name)
    for manifest_name in ('source_manifest.json', 'experiment_manifest.json'):
        for name, digest in read(BASE / manifest_name)['files'].items():
            path = BASE / name
            assert sha(path) == digest, (manifest_name, name)
            files[str(path)] = digest
    frozen_imports = (
        'global_dynamic_cache_20261025_v1/online_runtime.py',
        'dynamic_budget_value_20261103_v1/runtime_features.py',
        'world_read_diagnostic_20261020_v1/attention_probe.py',
    )
    for name in frozen_imports:
        path = ROOT.parent / name
        files[str(path)] = sha(path)
    files.update(read(ROOT / 'COHORT.json')['source_sha256'])
    schedule = read(ROOT / 'SCHEDULES.json')
    files[schedule['source']] = schedule['source_sha256']
    files.update(read(ROOT / 'PROTOCOL.json')['design_sources'])
    identity = read(ROOT / 'MODEL_IDENTITY.json')
    files[identity['source']] = identity['source_sha256']
    files[identity['assets']['stats']] = identity['assets']['stats_sha']
    for name, digest in files.items():
        assert sha(name) == digest, name
    target.write_text(json.dumps(dict(schema_version=1, files=files,
        scope='Per-run AFS snapshot plus frozen imported source; no mutable top-level src imports',
        model_identity=identity, checkpoint_verification='Pinned model_io verifies checkpoint SHA before loading',
        editing_policy='After sealing, no code/input changes; a change requires a new run/attempt identity before create'),
        ensure_ascii=False, indent=2) + '\n')
    main(True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    main(parser.parse_args().check)
