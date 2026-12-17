"""Merge four completed RoboTwin attention shards and analyze all 108 states."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from analyze_profile import analyze


ROOT = Path('/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1')
FIELDS = ('state_id', 'denoise_step', 'layer', 'head')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    plan_path = ROOT / 'FULL_PROFILE_PLAN.json'
    plan = json.loads(plan_path.read_text())
    assert sha256(ROOT / 'source_profile_v2/SOURCE_MANIFEST.json') == plan['source_manifest_sha256']
    assert sha256(ROOT / 'frozen_inputs_v1/FROZEN_INPUTS_COMPLETE.json') == plan['frozen_inputs_manifest_sha256']
    assert sorted(i for shard in plan['shards'] for i in shard['state_ids']) == list(range(108))
    output.mkdir(parents=True, exist_ok=False)
    raw = output / 'raw_attention'
    raw.mkdir()
    total = 0
    fieldnames = None
    shard_records = []
    with (output / 'head_profile_per_state.csv').open('w', newline='') as merged_stream:
        writer = None
        for shard in plan['shards']:
            root = Path(shard['output'])
            complete = json.loads((root / 'PROFILE_COMPLETE.json').read_text())
            metadata = json.loads((root / 'run_metadata.json').read_text())
            assert complete['state_ids'] == shard['state_ids']
            assert complete['raw_archives'] == 27 and complete['expected_rows'] == 194400
            assert metadata['source_manifest_sha256'] == plan['source_manifest_sha256']
            assert metadata['frozen_inputs_manifest_sha256'] == plan['frozen_inputs_manifest_sha256']
            assert metadata['checkpoint_sha256'] == plan['checkpoint_sha256']
            assert metadata['stats_sha256'] == plan['stats_sha256']
            for state_id in shard['state_ids']:
                archive = root / 'raw_attention' / f'state_{state_id:03d}.npz'
                assert archive.is_file() and archive.stat().st_size > 100_000_000
                (raw / archive.name).symlink_to(archive.resolve())
            counts = {state_id: 0 for state_id in shard['state_ids']}
            with (root / 'head_profile_per_state.csv').open(newline='') as stream:
                reader = csv.DictReader(stream)
                if fieldnames is None:
                    fieldnames = reader.fieldnames
                    assert fieldnames is not None and set(FIELDS) <= set(fieldnames)
                    writer = csv.DictWriter(merged_stream, fieldnames=fieldnames)
                    writer.writeheader()
                assert reader.fieldnames == fieldnames
                for row in reader:
                    state_id = int(row['state_id'])
                    assert state_id in counts
                    assert 0 <= int(row['denoise_step']) < 10
                    assert 0 <= int(row['layer']) < 30
                    assert 0 <= int(row['head']) < 24
                    counts[state_id] += 1
                    writer.writerow(row)
                    total += 1
            assert set(counts.values()) == {7200}, counts
            shard_records.append({'output': str(root), 'state_ids': shard['state_ids'],
                                  'rows': sum(counts.values())})
            print(json.dumps({'shard': root.name, 'rows': sum(counts.values()),
                              'total_rows': total}), flush=True)
    assert total == 777600
    (output / 'PROFILE_COMPLETE.json').write_text(json.dumps({
        'state_ids': list(range(108)), 'raw_archives': 108, 'expected_rows': total,
        'source_shards': shard_records, 'full_profile_plan_sha256': sha256(plan_path),
    }, indent=2) + '\n')
    analyze(output)
    (output / 'ANALYSIS_COMPLETE.json').write_text(json.dumps({
        'states': 108, 'rows': total, 'head_summary': 'head_profile_summary.csv',
        'candidate_sets': [f'candidate_{name}_heads.json' for name in ('video', 'action', 'mixed')],
    }, indent=2) + '\n')
    print('ANALYSIS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
