"""Independent canonical-replay harness with shared immutable RoboTwin assets."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'stage_timing_shift_20261118_v1'


def main():
    target = ROOT / 'robotwin_root'
    target.mkdir(exist_ok=True)
    for name in ('assets', 'description', 'envs', 'policy', 'task_config'):
        source = (PRIOR / 'robotwin_root' / name).resolve(strict=True)
        dest = target / name
        if dest.exists() or dest.is_symlink():
            assert dest.is_symlink() and dest.resolve(strict=True) == source
        else:
            dest.symlink_to(source, target_is_directory=True)
    (target / 'script').mkdir(exist_ok=True)
    source = PRIOR / 'robotwin_root/script/test_render.py'
    dest = target / 'script/test_render.py'
    text = source.read_text()
    assert '            exit()' not in text
    if dest.exists():
        assert dest.read_text() == text
    else:
        dest.write_text(text)
    from common import read, sha
    for task_cases in read(ROOT / 'CASES.json')['tasks'].values():
        for spec in task_cases:
            source_pair = Path(spec['source_pair']['path'])
            assert sha(source_pair) == spec['source_pair']['sha256'] == spec['pair_sha256']
            dest = Path(spec['pair_path'])
            assert dest.is_relative_to(ROOT / 'pairs')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                assert sha(dest) == spec['pair_sha256']
            else:
                dest.write_bytes(source_pair.read_bytes())
    print('TIMING_CONTRAST_HARNESS_READY', target)


if __name__ == '__main__':
    main()
