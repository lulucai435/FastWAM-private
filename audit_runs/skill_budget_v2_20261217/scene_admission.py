"""Deterministic new-scene admission with no policy-outcome selection.

This module is CPU-only. Simulator interaction remains in eval_policy.py.
"""
import json
import os
import traceback
from pathlib import Path


def expected_expert_rejection(error):
    """The one known native grasp-planner failure used by prior experiments."""
    if not isinstance(error, AssertionError):
        return False
    if str(error) != 'target_pose cannot be None for move action.':
        return False
    return any(f.filename.endswith('/envs/utils/action.py') and f.name == '__init__'
               for f in traceback.extract_tb(error.__traceback__))


def journal_path(root, task, scene_id):
    return Path(root) / 'pairs' / task / f"ADMISSION_{scene_id:04d}.jsonl"


def record_event(root, task, scene_id, seed, event, detail=None):
    """Admission records never receive policy success or policy actions."""
    assert event in {'candidate_started', 'expert_rejected', 'reconstruction_rejected',
                     'expert_accepted', 'canonical_saved', 'fatal_error'}
    row = dict(task=task, scene_id=int(scene_id), scene_seed=int(seed), event=event,
               policy_outcome_used_for_selection=False)
    if detail is not None:
        row['detail'] = str(detail)
    path = journal_path(root, task, scene_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def next_candidate(root, task, scene_id, task_seed_start, max_seed_candidates):
    """Independent predeclared seed interval for each geometry band scene.

    Only explicit expert/reconstruction rejections advance the candidate. Policy
    success and trigger time are never read, including on restart.
    """
    from common import protocol
    spec = protocol()
    root = Path(root)
    scene_id = int(scene_id)
    assert task in spec['tasks']
    assert 0 <= scene_id < spec['scenes_per_task']
    assert int(task_seed_start) == spec['task_seed_starts'][task]
    assert int(max_seed_candidates) == spec['max_seed_candidates']
    stride = int(spec['seed_stride'])
    assert stride >= int(max_seed_candidates)
    start = int(task_seed_start) + scene_id * stride
    rejected = set()
    path = journal_path(root, task, scene_id)
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert row['task'] == task
            if row['scene_id'] == scene_id and row['event'] in {
                    'expert_rejected', 'reconstruction_rejected'}:
                seed = int(row['scene_seed'])
                assert start <= seed < start + int(max_seed_candidates)
                rejected.add(seed)
    candidate = start
    while candidate in rejected:
        candidate += 1
    assert candidate < start + int(max_seed_candidates), (
        'Exceeded fixed per-scene admission candidate limit', task, scene_id, candidate)
    return candidate
