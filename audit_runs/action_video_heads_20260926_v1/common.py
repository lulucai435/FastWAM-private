"""Immutable inputs and provenance helpers."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/code/FastWAM')
SOURCE = ROOT / 'audit_runs/future_prior_e12_pilot_20260921_v1/source_v2'
SHARED = ROOT / 'audit_runs/previous_action_refinement_20260922_v1/frozen_v1'
ASSETS = ROOT / 'audit_runs/fixed_n_closed_loop_20260917_assets'
SOURCE_SHA = 'c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def catalog():
    source = SHARED / 'BASELINE_REPLAY_INPUTS.json'
    raw = read(source)
    assert sha(SHARED / 'BASELINE_INPUTS.json') == raw['baseline_inputs_sha256']
    groups = {}
    for row in raw['states']:
        groups.setdefault(tuple(row['key'][:3]), []).append(row)
    assert len(groups) == 36 and len(raw['states']) == 558
    selected = []
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r['key'][3])
        assert [r['key'][3] for r in rows] == list(range(len(rows)))
        for pos in sorted({0, len(rows) // 2, len(rows) - 1}):
            row = dict(rows[pos], id=len(selected), phase=('discovery' if key[2] == 0 else 'validation'))
            row['file'] = str(SHARED / row['observation_file'])
            assert sha(row['file']) == row['observation_sha256']
            selected.append(row)
    assert len(selected) == 108
    return dict(source=str(source), source_sha256=sha(source), states=selected,
                rule='First, floor(n/2), last plan in each of all 36 episodes; no success filtering',
                tasks=12, episodes=36, plans=108, discovery_episode=0, validation_episodes=[1, 2])


def verify_source():
    manifest = read(SOURCE / 'SOURCE_MANIFEST.json')
    digest = hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest()
    assert digest == SOURCE_SHA
    for row in manifest['files']:
        assert sha(SOURCE / row['path']) == row['sha256'], row['path']
    return digest
