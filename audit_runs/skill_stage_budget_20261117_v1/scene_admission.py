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


def journal_path(root, task):
    return Path(root) / 'pairs' / task / 'ADMISSION.jsonl'


def record_event(root, task, scene_id, seed, event, detail=None):
    """Admission records never receive policy success or policy actions."""
    assert event in {'candidate_started', 'expert_rejected', 'reconstruction_rejected',
                     'expert_accepted', 'canonical_saved', 'fatal_error'}
    row = dict(task=task, scene_id=int(scene_id), scene_seed=int(seed), event=event,
               policy_outcome_used_for_selection=False)
    if detail is not None:
        row['detail'] = str(detail)
    path = journal_path(root, task)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def next_candidate(root, task, scene_id, task_seed_start, max_seed_candidates):
    """Resume the fixed ascending search using only canonical/admission records."""
    root = Path(root)
    scene_id = int(scene_id)
    assert 0 <= scene_id < 3
    start = int(task_seed_start)
    if scene_id:
        previous = root / 'pairs' / task / f'{scene_id - 1:04d}.json'
        assert previous.is_file(), 'Earlier canonical scene must exist first'
        start = int(json.loads(previous.read_text())['scene_seed']) + 1
    rejected = set()
    path = journal_path(root, task)
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert row['task'] == task
            if row['scene_id'] == scene_id and row['event'] in {
                    'expert_rejected', 'reconstruction_rejected'}:
                rejected.add(int(row['scene_seed']))
    candidate = start
    while candidate in rejected:
        candidate += 1
    assert candidate >= int(task_seed_start)
    assert candidate - int(task_seed_start) < int(max_seed_candidates), (
        'Exceeded fixed task admission candidate limit', task, candidate)
    return candidate
