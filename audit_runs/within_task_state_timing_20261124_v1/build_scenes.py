"""Freeze scene candidates and a within-task, outcome-independent timing control."""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'stage_timing_shift_20261118_v1'
sys.path.insert(0, str(PREVIOUS))
from scene_perturbation import NATIVE, VERSION, validate_perturbation


TASK_STARTS = {'handover_block': 2081124000, 'hanging_mug': 2081134000}
DONOR_SEEDS = {'handover_block': 2411202601, 'hanging_mug': 2411202602}
BANDS = ['near', 'far', 'middle'] * 4
ARMS = ['fixed97', 'acquire_once', 'yoked_once']
STRIDE = 100
MAX_CANDIDATES = 100


def draw_donors(task):
    """Uniform permutation conditioned only on no scene receiving its own index."""
    rng = random.Random(DONOR_SEEDS[task])
    n = len(BANDS)
    while True:
        donor = list(range(n))
        rng.shuffle(donor)
        if all(recipient != source for recipient, source in enumerate(donor)):
            return donor


def freeze(path, obj, check):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f'Existing frozen design differs from generator: {path}')
    elif check:
        raise FileNotFoundError(path)
    else:
        with path.open('x') as f:
            f.write(data)


def build(check):
    source = PREVIOUS / 'PROTOCOL.json'
    position_bands = json.loads(source.read_text())['position_bands']
    cases = {}
    donor_maps = {}
    seed_pool = set()
    for task, start in TASK_STARTS.items():
        rows = []
        donors = draw_donors(task)
        for scene, band in enumerate(BANDS):
            first_seed = start + scene * STRIDE
            interval = set(range(first_seed, first_seed + MAX_CANDIDATES))
            assert not interval.intersection(seed_pool)
            seed_pool.update(interval)
            xlim, ylim = position_bands[task][band]
            pos = {'version': VERSION, 'band': band, 'xlim': xlim,
                   'ylim': ylim, 'object_attribute': NATIVE[task]['object_attribute']}
            validate_perturbation(task, {'perturbation': pos})
            control_index = scene * len(ARMS)
            for index, arm in enumerate(ARMS):
                row = {'task': task, 'case_id': control_index + index,
                       'scene_id': scene, 'kind': 'prospective_within_task_timing',
                       'name': arm, 'arm': arm, 'control_index': control_index,
                       'seed_interval_start': first_seed,
                       'seed_interval_end_exclusive': first_seed + MAX_CANDIDATES,
                       'perturbation': pos}
                if arm == 'yoked_once':
                    row['donor_scene_id'] = donors[scene]
                rows.append(row)
        assert Counter(BANDS) == {'near': 4, 'middle': 4, 'far': 4}
        assert sorted(donors) == list(range(len(BANDS)))
        donor_maps[task] = donors
        cases[task] = rows
    design = {'tasks': list(TASK_STARTS), 'arms': ARMS, 'scenes_per_task': len(BANDS),
              'task_seed_starts': TASK_STARTS, 'seed_stride': STRIDE,
              'max_seed_candidates': MAX_CANDIDATES, 'scene_bands_order': BANDS,
              'position_bands': position_bands, 'donor_shuffle_seeds': DONOR_SEEDS,
              'donor_scene_by_recipient': donor_maps,
              'donor_assignment': 'uniform within-task derangement, first draw without fixed points; independent of bands, observations, timing and outcomes',
              'position_bounds_source': str(source.relative_to(ROOT.parent)),
              'position_bounds_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    freeze(ROOT / 'SCENE_DESIGN.json', design, check)
    freeze(ROOT / 'CASES.json', {'tasks': cases, 'policy_outcome_used_for_selection': False}, check)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Recompute and compare both frozen files')
    build(parser.parse_args().check)
