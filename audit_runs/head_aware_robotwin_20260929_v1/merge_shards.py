"""Merge verified disjoint profile or causal shards into complete audit inputs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


EXPECTED_STATES = set(range(108))


def read(path):
    return json.loads(path.read_text())


def merge_csv(shards, output, name, rows_per_state):
    target = output / name
    seen = set()
    count = 0
    with target.open('w', newline='') as dst:
        writer = None
        for source, states in shards:
            with (source / name).open(newline='') as src:
                reader = csv.DictReader(src)
                if writer is None:
                    writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
                    writer.writeheader()
                else:
                    assert reader.fieldnames == writer.fieldnames
                counts = {state: 0 for state in states}
                for row in reader:
                    state = int(row['state_id'])
                    assert state in counts
                    counts[state] += 1
                    writer.writerow(row)
                    count += 1
                assert all(value == rows_per_state for value in counts.values()), counts
                seen.update(counts)
    assert seen == EXPECTED_STATES and count == 108 * rows_per_state
    return count


def merge_profile(sources, output):
    shards = []
    identities = set()
    seen = set()
    for source in sources:
        complete = read(source / 'PROFILE_COMPLETE.json')
        states = set(complete['state_ids'])
        assert states and states <= EXPECTED_STATES and not (states & seen)
        assert complete['raw_archives'] == len(states)
        seen |= states
        meta = read(source / 'run_metadata.json')
        identities.add(tuple(meta.get(key) for key in ('checkpoint_sha256', 'stats_sha256',
                                                      'source_manifest_sha256', 'cohort_sha256',
                                                      'frozen_inputs_manifest_sha256')))
        shards.append((source, states))
    assert seen == EXPECTED_STATES and len(identities) == 1
    output.mkdir(parents=True, exist_ok=False)
    archive_dir = output / 'raw_attention'; archive_dir.mkdir()
    for source, states in shards:
        for state in states:
            archive = source / 'raw_attention' / f'state_{state:03d}.npz'
            assert archive.is_file() and archive.stat().st_size > 0
            (archive_dir / archive.name).symlink_to(archive.resolve())
    rows = merge_csv(shards, output, 'head_profile_per_state.csv', 10 * 30 * 24)
    merged_meta = read(shards[0][0] / 'run_metadata.json')
    merged_meta['selected_states'] = sorted(seen)
    merged_meta['source_shards'] = [str(source.resolve()) for source, _ in shards]
    (output / 'run_metadata.json').write_text(json.dumps(merged_meta, indent=2) + '\n')
    (output / 'PROFILE_COMPLETE.json').write_text(json.dumps({
        'state_ids': sorted(seen), 'raw_archives': len(seen), 'expected_rows': rows,
        'source_shards': [str(source.resolve()) for source, _ in shards],
        'identity': list(identities)[0],
    }, indent=2) + '\n')


def merge_causal(sources, output):
    shards = []
    seen = set()
    controls = None
    identities = set()
    candidate_counts = set()
    for source in sources:
        complete = read(source / 'CAUSAL_COMPLETE.json')
        states = set(complete['state_ids'])
        assert states and states <= EXPECTED_STATES and not (states & seen)
        assert complete['candidate_heads'] > 0
        candidate_counts.add(complete['candidate_heads'])
        assert complete['sham_rows'] == len(states) * complete['candidate_heads'] * 2
        identities.add(complete['profile_run_metadata_sha256'])
        seen |= states
        current_controls = read(source / 'random_controls.json')
        if controls is None:
            controls = current_controls
        else:
            assert controls == current_controls
        shards.append((source, states))
    assert seen == EXPECTED_STATES and len(identities) == len(candidate_counts) == 1
    count = candidate_counts.pop()
    output.mkdir(parents=True, exist_ok=False)
    single = merge_csv(shards, output, 'single_forward_intervention.csv', count * 2 * 2 * 3)
    full = merge_csv(shards, output, 'full_denoise_intervention.csv', count * 2 * 2)
    sham = merge_csv(shards, output, 'sham_calibration.csv', count * 2)
    (output / 'random_controls.json').write_text(json.dumps(controls, indent=2) + '\n')
    (output / 'CAUSAL_COMPLETE.json').write_text(json.dumps({
        'state_ids': sorted(seen), 'candidate_heads': count,
        'single_rows': single, 'full_rows': full, 'sham_rows': sham,
        'profile_run_metadata_sha256': identities.pop(),
        'source_shards': [str(source.resolve()) for source, _ in shards],
    }, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('profile', 'causal'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('shards', nargs='+', type=Path)
    args = parser.parse_args()
    paths = [path.resolve() for path in args.shards]
    assert len(paths) == len(set(paths))
    (merge_profile if args.kind == 'profile' else merge_causal)(paths, args.output.resolve())
