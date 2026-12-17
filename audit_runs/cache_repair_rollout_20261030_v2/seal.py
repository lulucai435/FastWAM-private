"""Freeze evaluation source, canonical scenes, and all transitive manifests."""
from prepare import ROOT, OLD, PARENT, CLIFF, PREVIOUS, read, sha, write
from pathlib import Path


def main():
    assert not (ROOT/'MANIFEST.json').exists(), 'Already sealed'
    required = ['run_common.py', 'sr_adapter.py', 'run_shard.py', 'analyze.py', 'baseline_resume.py',
                'baseline_worker.sh', 'worker.sh', 'submit.py', 'test_repair.py', 'PROTOCOL.json',
                'CANONICAL_SCENES.json', 'REPAIR_SCHEDULES.json', 'LOCAL_VALIDATION.json',
                'gpu_preflight.py', 'test_runtime_binding.py', 'global60_resume.py', 'global60_worker.sh',
                'RECOVERY_INVENTORY.json',
                'robotwin_root/script/eval_policy.py', 'jobs/RESOURCE_TEMPLATE.json']
    for name in required:
        assert (ROOT/name).is_file(), name
    assert read(ROOT/'LOCAL_VALIDATION.json')['passed']
    pins = {}
    visited = set()

    def pin(path, expected=None):
        path = Path(path).resolve()
        if str(path) in pins:
            assert expected is None or pins[str(path)] == expected, str(path)
            return
        actual = sha(path)
        assert expected is None or actual == expected, str(path)
        assert str(path) not in pins or pins[str(path)] == actual, str(path)
        pins[str(path)] = actual

    def merge(manifest_path):
        manifest_path = Path(manifest_path)
        if str(manifest_path) in visited:
            return
        visited.add(str(manifest_path))
        pin(manifest_path)
        content = read(manifest_path)
        for name, digest in content['files'].items():
            path = Path(name)
            if not path.is_absolute():
                path = manifest_path.parent/path
            pin(path, digest)
        for name in content.get('dependency_manifests', []):
            merge(name)
    for dependency in [PARENT/'MANIFEST.json', *[PARENT/f'recovery_v{i}/MANIFEST.json' for i in (1,2,3)],
                       OLD/'MANIFEST.json', OLD/'retry_20261029_v2/MANIFEST.json', PREVIOUS/'MANIFEST.json']:
        merge(dependency)
    # Selection is the completed offline diagnostic; only the frozen two masks are deployed.
    for name in ('MANIFEST.json', 'SCHEDULES.json', 'RESULTS.json', 'ANALYSIS_PROVENANCE.json'):
        pin(CLIFF/name)
    for path, digest in read(ROOT/'CANONICAL_SCENES.json')['files'].items():
        pin(path, digest)
    for pattern in ('*.py','*.sh','*.json','jobs/*/plan.json','jobs/RESOURCE_TEMPLATE.json','robotwin_root/script/eval_policy.py',
                    'pre_submission_revisions/001/*'):
        for path in ROOT.glob(pattern):
            pin(path)
    write(ROOT/'MANIFEST.json', dict(files=pins, dependency_manifests=[],
          flattened_dependency_manifests=sorted(visited), expected_rollouts=480,
          baseline_continuation=read(ROOT/'PROTOCOL.json')['required_baseline_continuation'], code_and_scenes_frozen=True))
    print('SEALED',len(pins),'files')


if __name__ == '__main__':
    main()
