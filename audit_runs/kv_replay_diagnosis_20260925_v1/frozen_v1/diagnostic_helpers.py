"""Small CPU-testable observational helpers; no production behavior changes."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
AUDITS = Path('/data/code/FastWAM/audit_runs')
PREVIOUS = AUDITS / 'future_kv_reliability_20260925_v1/frozen_v2'
RAW = Path('/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1')
SOURCE = AUDITS / 'one_pass_future_kv_20260924_v1/source_v1'
ASSETS = AUDITS / 'fixed_n_closed_loop_20260917_assets'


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
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [cpu(v) for v in value]
    return value


def difference(actual, reference):
    if actual.shape != reference.shape:
        return dict(shape_equal=False, actual_shape=list(actual.shape), reference_shape=list(reference.shape), exact=False)
    a, b = actual.detach().cpu().double(), reference.detach().cpu().double()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    result = dict(shape_equal=True, exact=torch.equal(actual.cpu(), reference.cpu()),
                  actual_dtype=str(actual.dtype), reference_dtype=str(reference.dtype),
                  finite=finite, elements=a.numel(), changed_elements=int((a != b).sum()))
    if not finite:
        return dict(**result, max_abs=None, mean_abs=None, rmse=None, relative_l2=None)
    delta = a - b
    return dict(**result, max_abs=float(delta.abs().max()), mean_abs=float(delta.abs().mean()),
                rmse=float(delta.square().mean().sqrt()), relative_l2=float(delta.norm() / b.norm().clamp_min(1e-12)))


def compare_kv(actual, reference):
    if actual.shape != reference.shape or actual.ndim != 4 or actual.shape[1] != 2:
        raise ValueError('KV requires [layers,2,tokens,channels]')
    rows = [dict(layer=i, K=difference(actual[i, 0], reference[i, 0]),
                 V=difference(actual[i, 1], reference[i, 1])) for i in range(len(actual))]
    return dict(all_exact=all(r[k]['exact'] for r in rows for k in ('K', 'V')),
                first_different_layer=next((r['layer'] for r in rows if not (r['K']['exact'] and r['V']['exact'])), None),
                layers=rows)


def archive(path, value):
    with Path(path).open('xb') as f:
        torch.save(cpu(value), f)
    return dict(file=Path(path).name, sha256=sha(path))


def sequence(order):
    if order not in ('recovery', 'historical'):
        raise ValueError(order)
    prefix = [(f'prefix_seed{s}', 0, s, False) for s in (71, 72, 73, 74)]
    target = [('first', 1, 71, False), ('repeat', 1, 71, False), ('traced', 1, 71, True)]
    return (prefix + target if order == 'historical' else target + prefix) + [('after_prefix', 1, 71, False)]


@contextmanager
def capture_steps(model):
    """External wrapper only; never hooks inside or recompiles the core."""
    name = '_denoise_action_with_video_cache_compiled'
    original = getattr(model, name)
    records = []

    def wrapped(**kw):
        row = dict(input=cpu(kw['latents_action']), timestep=cpu(kw['timestep_action']))
        value = original(**kw)
        row['velocity'] = cpu(value)
        records.append(row)
        return value

    setattr(model, name, wrapped)
    try:
        yield records
    finally:
        setattr(model, name, original)
