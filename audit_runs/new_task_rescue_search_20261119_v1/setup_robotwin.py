"""Independent canonical-replay harness with shared immutable RoboTwin assets."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'cross_task_budget_pilot_20261119_v1'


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
    print('NEW_TASK_RESCUE_ROBOTWIN_HARNESS_READY', target)


if __name__ == '__main__':
    main()
