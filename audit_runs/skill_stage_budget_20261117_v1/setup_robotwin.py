"""Materialize only the new eval harness; share immutable RoboTwin resources."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'low97_rescue_20261112_v2'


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
    test_source = PRIOR / 'robotwin_root/script/test_render.py'
    test_dest = target / 'script/test_render.py'
    # A rendering failure must produce a nonzero process exit, not silent exit(0).
    text = test_source.read_text()
    assert text.count('            exit()') == 1
    text = text.replace('            exit()', '            raise')
    if test_dest.exists():
        assert test_dest.read_text() == text
    else:
        test_dest.write_text(text)
    state_dest = ROOT / 'scene_state.py'
    if state_dest.exists():
        assert state_dest.read_bytes() == (PRIOR / 'scene_state.py').read_bytes()
    else:
        shutil.copyfile(PRIOR / 'scene_state.py', state_dest)
    print('NEW_ROBOTWIN_HARNESS_READY', target)


if __name__ == '__main__':
    main()
