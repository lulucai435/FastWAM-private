"""Frozen exploratory control-value experiment; durable verified lane outputs."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / 'control_feature_budget_20261027_v1'
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'
DYNAMIC = ROOT.parent / 'global_dynamic_cache_20261025_v1'
BUDGETS = (0, 25, 50, 75)
CALLS = (300, 232, 165, 97)
LANES = ('readout', 'functional')


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def verify():
    for path, expected in read(ROOT/'MANIFEST.json')['files'].items():
        assert sha(path) == expected, path


def save_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def seal(folder, files, **meta):
    folder = Path(folder)
    values = {str(f): sha(folder/f) for f in files}
    receipt = dict(manifest_sha256=sha(ROOT/'MANIFEST.json'), files=values, **meta)
    if (folder/'COMPLETE.json').exists():
        assert read(folder/'COMPLETE.json') == receipt, 'Refusing incompatible completed output'
        return
    dump(folder/'COMPLETE.json', receipt)


def checked(folder):
    folder = Path(folder)
    if not (folder/'COMPLETE.json').exists():
        return False
    receipt = read(folder/'COMPLETE.json')
    assert receipt['manifest_sha256'] == sha(ROOT/'MANIFEST.json'), folder
    for path, expected in receipt['files'].items():
        assert sha(folder/path) == expected, folder/path
    for path, expected in receipt.get('state_receipts', {}).items():
        assert sha(path) == expected, path
    return receipt


def records(group):
    assert group in ('development', 'test')
    rows = read(PILOT/'jobs'/group/'inputs/INPUTS.json')
    assert len(rows) == (395 if group == 'development' else 142)
    return rows


def state_dir(lane, group, index):
    assert lane in LANES
    return ROOT/'collected'/lane/group/f'{index:05d}'


def progress(lane, **values):
    dump(ROOT/'jobs'/lane/'PROGRESS.json', values)
    print('PROGRESS', lane, values, flush=True)
