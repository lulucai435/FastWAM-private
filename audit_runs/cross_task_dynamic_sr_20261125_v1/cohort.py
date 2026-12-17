"""Frozen RoboTwin roster and native success-check initialization for paired replay."""
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent
ROBOTWIN = AUDIT/'next_wam_20261022_v1/fastwam_source/third_party/RoboTwin'
NATIVE_LIMITS = ROBOTWIN/'task_config/_eval_step_limit.yml'
LEGACY_ROSTER = AUDIT/'corrected_budget_sr_20261109_v1/TASKS.json'
PILOT_ROSTER = AUDIT/'cross_task_budget_pilot_20261119_v1/PROTOCOL.json'

# All names are taken from the version of the evaluator actually used by FastWAM.
# Static metadata only: no outcomes or records from previous policy runs are read.
ALL_TASKS = tuple(sorted(line.split(':', 1)[0] for line in NATIVE_LIMITS.read_text().splitlines() if line.strip()))
LEGACY_TASKS = tuple(row['official_task_name'] for row in json.loads(LEGACY_ROSTER.read_text()))
PRIOR_PILOT_TASKS = tuple(json.loads(PILOT_ROSTER.read_text())['tasks'])
EXPANSION_TASKS = tuple(t for t in ALL_TASKS if t not in LEGACY_TASKS)
SCREEN_TASKS = ALL_TASKS
assert len(set(ALL_TASKS)) == len(ALL_TASKS) == 50
assert len(set(LEGACY_TASKS)) == len(LEGACY_TASKS) == 12
assert len(EXPANSION_TASKS) == 38
assert len(set(PRIOR_PILOT_TASKS)) == 4 and set(PRIOR_PILOT_TASKS) <= set(EXPANSION_TASKS)


def restore_native_state(task, env, episode_info):
    """Run after native setup, before executing a policy or checking success."""
    if task == 'open_laptop':
        from envs.open_laptop import ArmTag, get_face_prod
        face_prod = get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        arm = ArmTag('left' if face_prod > 0 else 'right')
    elif task in ('place_object_scale', 'put_object_cabinet'):
        from envs.utils import ArmTag
        pose = env.object.get_pose().p
        arm = ArmTag('right' if pose[0] > 0 else 'left')
    else:
        if task not in ALL_TASKS:
            raise ValueError(f'Unknown RoboTwin task {task}')
        return {}
    if str(arm) != episode_info['{a}']:
        raise ValueError(f'Canonical instruction disagrees with the initial arm for {task}')
    env.arm_tag = arm
    restored = {'arm_tag': str(arm)}
    if task == 'put_object_cabinet':
        env.origin_z = float(pose[2])
        restored['origin_z'] = env.origin_z
    return restored


def native_inventory():
    """Verify roster intersection and audit references to literal asset directories."""
    descriptions = ROBOTWIN/'description/task_instruction'
    envs = ROBOTWIN/'envs'
    sources = {f.stem for f in envs.glob('[a-z]*.py')}
    if sources != set(ALL_TASKS) or {f.stem for f in descriptions.glob('*.json')} != sources:
        raise ValueError('Native source, instruction, and evaluation task lists differ')
    checked_assets = set()
    for task in ALL_TASKS:
        tree = ast.parse((envs/f'{task}.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == task)
        methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
        assert {'setup_demo','load_actors','play_once','check_success'} <= methods
        for node in ast.walk(cls):
            if isinstance(node,ast.Constant) and isinstance(node.value,str):
                if re.fullmatch(r'[0-9]{3}_[A-Za-z0-9_-]+',node.value):
                    checked_assets.add(node.value)
    missing = [s for s in sorted(checked_assets) if not (ROBOTWIN/'assets/objects'/s).is_dir()]
    if missing:
        raise FileNotFoundError(f'Missing static object asset directories: {missing}')
    return {'tasks': len(sources), 'literal_asset_directories': len(checked_assets)}


if __name__ == '__main__':
    print(json.dumps(native_inventory()))
