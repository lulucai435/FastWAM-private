"""Local, versioned analysis of completed causal rescue interventions."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'low97_rescue_20261112_v2'


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def high_steps(case):
    if case['kind'] == 'fixed':
        assert case['budget'] == 97
        return set()
    return set(range(case['start'], case['start'] + case['width']))


def match_prefix(low, high, index):
    if min(len(low['plans']), len(high['plans'])) <= index:
        return False
    for a, b in zip(low['plans'][:index], high['plans'][:index]):
        if any(a[k] != b[k] for k in ('budget', 'input_sha256', 'action_sha256')):
            return False
    return low['plans'][index]['input_sha256'] == high['plans'][index]['input_sha256']

