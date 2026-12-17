"""Freeze execution inputs; validate historical bulk artifacts when reporting them."""
import ast
import subprocess
from pathlib import Path
from run_common import ROOT, METHODS, SCHEDULE_SOURCE, read, write, sha, fixed_schedule, schedule_metadata, canonical_pair


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    old = ROOT.parent / 'weighted138_sr_20261104_v1'
    previous = read(old / 'MANIFEST.json')['files']
    pins = {}
    def pin(path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        assert expected is None or actual == expected, str(path)
        assert str(path) not in pins or pins[str(path)] == actual
        pins[str(path)] = actual
    # Preserve all previously frozen code/configuration. Historical videos and
    # tensors are verified on use by load_episode rather than reread at startup.
    for filename, digest in previous.items():
        if Path(filename).suffix in {'.py', '.sh', '.yaml', '.yml'}:
            pin(filename, digest)
    for name in ('MANIFEST.json', 'BASELINE_REUSE_AUDIT.json', 'CANONICAL_SCENES.json'):
        pin(old / name)
        if name != 'MANIFEST.json':
            assert sha(ROOT / name) == previous[str(old / name)]
    assert read(ROOT / 'BASELINE_REUSE_AUDIT.json')['passed']
    protocol = read(ROOT / 'PROTOCOL.json')
    assert len(protocol['tasks']) == 12 and protocol['expected_rollouts'] == 240
    records = [schedule_metadata(m) for m in METHODS]
    assert [r['layer_calls'] for r in records] == [124, 97]
    for method in METHODS:
        assert 300-sum(map(sum, fixed_schedule(method))) == schedule_metadata(method)['layer_calls']
    for task in protocol['tasks']:
        for i in range(10):
            canonical_pair(task, i)
    for filename, digest in read(ROOT / 'CANONICAL_SCENES.json')['files'].items():
        pin(filename, digest)
    pin(SCHEDULE_SOURCE, protocol['candidate_source_sha256'])
    pin(SCHEDULE_SOURCE.parent / 'SOURCE_MANIFEST.json')
    for name in ('BASE_EXECUTION_MANIFEST.json',):
        pin(ROOT.parent / 'action_residual_acs_20261019_v1' / name)
    pin(ROOT.parent / 'global_dynamic_rollout_20261026_v1/MANIFEST.json')
    pin(ROOT.parent / 'cache_repair_rollout_20261030_v2/MANIFEST.json')
    graphics = Path(protocol['render_env'])
    pin(graphics)
    for path in (graphics.parent / 'graphics_overlay').iterdir():
        if path.is_file():
            pin(path)
    renderer = SCHEDULE_SOURCE.parent / 'sr_preflight/nonmig_graphics_overlay_20261108_v1/renderer/result.json'
    assert read(renderer)['passed']
    pin(renderer)
    for path in ROOT.glob('*.py'):
        ast.parse(path.read_text())
    subprocess.run(['bash', '-n', str(ROOT/'worker.sh')], check=True)
    assert sha(ROOT/'robotwin_root/script/eval_policy.py') == sha(old/'robotwin_root/script/eval_policy.py')
    write(ROOT/'LOCAL_VALIDATION.json', dict(passed=True, scenes=120, new_rollouts=240,
        schedules=records, original_evaluator_unchanged=True, syntax_checked=True,
        deferred_checks='Actual scene hashes and backend gates before first action; historical record/runtime/video hashes at paired analysis.'))
    for pattern in ('*.py', '*.sh', '*.json', 'robotwin_root/script/*'):
        for path in ROOT.glob(pattern):
            if path.is_file():
                pin(path)
    write(ROOT/'MANIFEST.json', dict(files=pins, expected_new_rollouts=240,
        reused_control_records=240, max_workers=1, source_template=str(old),
        verification_scope='Frozen inherited code/config, new execution code/config, canonical scenes and rendering overlay; historical bulk artifacts validated when loaded for comparison.'))
    print('SEALED', len(pins), 'files; 120 canonical scenes; 240 new rollouts', flush=True)


if __name__ == '__main__':
    main()
