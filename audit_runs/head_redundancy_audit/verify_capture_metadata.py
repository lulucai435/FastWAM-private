"""Lightweight shard check; full array validation runs in the SCO analysis job."""
from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import zipfile
from pathlib import Path

LAYERS = [0, 5, 10, 14, 15, 17, 20, 23, 25, 27, 28, 29]


def header(stream):
    assert stream.read(6) == b'\x93NUMPY'
    version = tuple(stream.read(2))
    assert version in ((1, 0), (2, 0), (3, 0)), version
    size = 2 if version == (1, 0) else 4
    length = int.from_bytes(stream.read(size), 'little')
    assert 0 < length < 65536
    return ast.literal_eval(stream.read(length).decode('utf-8'))


def verify(directory, state_ids):
    expected = sorted(state_ids)
    assert len(expected) == len(set(expected)) and expected
    marker = json.loads((directory / 'DIVERSITY_CAPTURE_COMPLETE.json').read_text())
    assert sorted(marker['state_ids']) == expected and marker['states'] == len(expected)
    assert marker['layers'] == LAYERS and marker['observer_parity'] == 'bitwise'
    assert marker['projection_bias_assigned_to_heads'] is False
    assert marker['gate_applied'] is True
    assert sorted(p.name for p in directory.glob('state_*.npz')) == [f'state_{sid:03d}.npz' for sid in expected]
    log = directory.with_suffix('.worker.log').read_text()
    records = [json.loads(line) for line in log.splitlines() if line.startswith('{"state_id":')]
    assert sorted(row['state_id'] for row in records) == expected
    assert all(row['baseline_parity'] == 'bitwise' for row in records)
    assert 'worker_exit_status=0' in log and 'Traceback (most recent call last)' not in log
    maximum = 0.0
    for sid in expected:
        with zipfile.ZipFile(directory / f'state_{sid:03d}.npz') as archive:
            for name in ('attention_cosine', 'pre_cosine', 'gated_cosine',
                         'pre_norm', 'gated_norm', 'pre_valid', 'gated_valid'):
                with archive.open(name + '.npy') as stream:
                    info = header(stream)
                shape = (10, 12, 32, 24, 24) if name.endswith('cosine') else (10, 12, 32, 24)
                assert info['shape'] == shape, (sid, name, info)
            with archive.open('projection_decomposition_relative_error.npy') as stream:
                info = header(stream)
                assert info['shape'] == (10, 12) and info['descr'] in ('<f4', '<f8')
                format_code = 'f' if info['descr'] == '<f4' else 'd'
                values = struct.unpack('<120' + format_code, stream.read())
                assert all(math.isfinite(value) and 0 <= value < 1e-4 for value in values)
                maximum = max(maximum, max(values))
    return {'validated_states': len(expected), 'baseline_parity': 'bitwise',
            'max_decomposition_relative_error': maximum,
            'validation_scope': 'completion, log, NPZ headers, and tiny projection error arrays; full arrays checked on SCO'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--state-ids', required=True, nargs='+', type=int)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.state_ids), indent=2))
