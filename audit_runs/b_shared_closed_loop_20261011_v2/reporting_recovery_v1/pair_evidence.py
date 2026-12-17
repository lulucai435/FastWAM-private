"""Check the canonical initialization artifacts used by the rollout hooks."""
import hashlib
import json
import math


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def rng(state):
    return (isinstance(state, dict) and set(state) == {'python', 'numpy', 'torch'}
            and isinstance(state['python'], list) and len(state['python']) == 3
            and isinstance(state['numpy'], list) and len(state['numpy']) == 5
            and isinstance(state['torch'], list) and len(state['torch']) > 0)


def canonical_pair_evidence(root, stage, row):
    """Return file hashes and checks, not an assertion of seed-only pairing.

    Runtime source additionally compares each method's actual initial observation
    to these files before its first policy step. Missing artifacts invalidate the
    report even when per-episode seeds happen to match.
    """
    base = root / 'pairs' / stage / row['benchmark']
    episode = int(row['episode_id'])
    paths = []
    try:
        if row['benchmark'] == 'libero':
            base = base / row['suite'] / str(row['task_id'])
            paths = [base / f'{episode:04d}.rng.json', base / f'{episode:04d}.obs.json']
            state, obs = [json.loads(p.read_text()) for p in paths]
            assert sha(state['initial_state_sha'])
            assert state['initial_state_sha'] == row['initial_state_or_scene_seed']
            assert rng(state['rng'])
            assert isinstance(obs, dict) and len(obs) > 0 and all(sha(h) for h in obs.values())
        else:
            base = base / row['task_name'] / row['condition']
            paths = [base / f'{episode:04d}.json']
            state = json.loads(paths[0].read_text())
            assert state['episode_id'] == episode
            assert state['scene_seed'] == row['initial_state_or_scene_seed']
            assert state['instruction'] == row['instruction']
            assert rng(state['setup_rng']) and 'episode_info' in state
            obs = state['observation_hashes']
            assert set(obs) == {'head_camera', 'left_camera', 'right_camera', 'joint_state'}
            assert all(sha(h) for h in obs.values())
            assert state['actors']
            for actor in state['actors']:
                assert isinstance(actor['name'], str)
                assert len(actor['p']) == 3 and len(actor['q']) == 4
                assert all(math.isfinite(v) for v in actor['p'] + actor['q'])
        return {'verified': True, 'files': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    except (AssertionError, KeyError, TypeError, ValueError, OSError):
        return {'verified': False, 'files': [str(p.relative_to(root)) for p in paths]}
