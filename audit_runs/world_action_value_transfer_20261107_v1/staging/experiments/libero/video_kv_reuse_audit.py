"""Offline E10 Video-KV audit primitives; no environment, gate or policy control."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

SAMPLERS = {'full_n10': (10, 1.0), 'zero_n1_s050': (1, 0.5)}
SIGNALS = ('l2', 'relative', 'cosine')
EPSILON = 1e-12


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def build_catalog(shared, *, verify_files=True):
    """Recover all adjacent plans, without success filtering or cross-episode pairs."""
    shared = Path(shared).resolve()
    inputs = shared / 'BASELINE_INPUTS.json'
    replay_path = shared / 'BASELINE_REPLAY_INPUTS.json'
    baseline, replay = json.loads(inputs.read_text()), json.loads(replay_path.read_text())
    assert replay['baseline_inputs_sha256'] == sha256(inputs)
    episodes = {(e['suite'], e['task'], e['episode']): e for e in baseline['episodes']}
    expected_episodes = {(s, t, e) for s in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
                         for t in range(3) for e in range(3)}
    assert len(baseline['episodes']) == len(episodes) == 36 and set(episodes) == expected_episodes
    assert sum(e['baseline_plans'] for e in episodes.values()) == 558
    states = {}
    for row in replay['states']:
        key = tuple(row['key'])
        assert key not in states and key[:3] in episodes
        assert row['instruction'] == episodes[key[:3]]['instruction']
        assert row['source_episode_sha256'] == episodes[key[:3]]['source_sha256']
        assert row['env_step'] == 30 + 10 * key[3]
        path = shared / row['observation_file']
        assert path.resolve().is_relative_to(shared)
        if verify_files:
            assert sha256(path) == row['observation_sha256']
        states[key] = row
    assert len(states) == len(replay['states']) == 558
    transitions, task_keys = [], sorted({k[:2] for k in episodes})
    for identity, episode in sorted(episodes.items()):
        keys = [(*identity, i) for i in range(episode['baseline_plans'])]
        assert {k for k in states if k[:3] == identity} == set(keys)
        if verify_files:
            path = Path(episode['source_path'])
            # The control CCI also exposes /share; ACP mounts this user's same
            # AFS subtree at /data. Accept only this explicit, hash-checked alias.
            prefix = Path('/share/L202500128')
            if not path.exists() and path.is_relative_to(prefix):
                path = Path('/data') / path.relative_to(prefix)
            assert sha256(path) == episode['source_sha256']
            raw = json.loads(path.read_text())
            assert raw['success'] == episode['baseline_success']
            assert len(raw['replans']) == len(keys)
            assert raw['configured_replan_steps'] == 10 and raw['action_horizon'] == 32
            assert raw['initial_state'] == episode['initial_state']
        # Prespecified, outcome-independent negative control: next task cyclically,
        # episode zero / first plan. Never select donors by measured action error.
        donor_task = task_keys[(task_keys.index(identity[:2]) + 1) % len(task_keys)]
        donor = (*donor_task, 0, 0)
        assert donor in states and donor[:2] != identity[:2]
        for previous, current in zip(keys, keys[1:]):
            assert states[current]['env_step'] - states[previous]['env_step'] == 10
            transitions.append(dict(previous=list(previous), current=list(current),
                                    wrong_donor=list(donor), baseline_success=episode['baseline_success']))
    assert len(transitions) == 522
    return dict(schema_version=1, episodes=36, tasks=12, plans=558, transitions=transitions,
                failed_episodes=[list(k) for k, e in sorted(episodes.items()) if not e['baseline_success']],
                inputs_sha256=sha256(inputs), replay_inputs_sha256=sha256(replay_path),
                donor_rule='Next sorted distinct (suite, task), episode 0, plan 0; fixed before inference',
                source_directory=str(shared), states=replay['states'])


def latent_drift(current, previous):
    """GPU-capable cheap metrics. No .item()/host copy inside the timed calculation.

    L2 is RMS change. Relative norm uses ||previous||+1e-12. Cosine uses
    max(||current||*||previous||,1e-12); identical zero vectors have drift zero.
    """
    if current.shape != previous.shape:
        raise ValueError('Latent shapes differ')
    a, b = current.float().flatten(), previous.float().flatten()
    if not a.numel():
        raise ValueError('Empty latents')
    delta, na, nb = torch.linalg.vector_norm(a - b), torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    cosine = 1 - (torch.dot(a, b) / (na * nb).clamp_min(EPSILON)).clamp(-1, 1)
    cosine = torch.where((na == 0) & (nb == 0), torch.zeros_like(cosine), cosine)
    return torch.stack((delta / a.numel() ** .5, delta / (nb + EPSILON), cosine))


def action_errors(reused, fresh):
    a, b = np.asarray(reused, dtype=np.float64), np.asarray(fresh, dtype=np.float64)
    if a.shape != (32, 7) or b.shape != (32, 7) or not np.isfinite([a, b]).all():
        raise ValueError('Expected two finite normalized H32 actions')
    return {name: float(np.sqrt(np.mean((a[:k] - b[:k]) ** 2)))
            for name, k in (('k4', 4), ('k10', 10), ('h32', 32))}


def kv_drift(current, previous):
    """Oracle only: concatenate K/V conceptually per layer, weight global by elements.

    Returns RMS, relative-L2 and cosine drift for each layer and all elements.
    Compute outside fresh/reuse timing: fresh KV is not a deployable gate input.
    """
    if len(current) != 2 or len(previous) != 2:
        raise ValueError('Expected (K_layers,V_layers)')
    n = len(current[0])
    if not n or any(len(seq) != n for seq in (*current, *previous)):
        raise ValueError('Layer count mismatch')
    sums, counts = [], []
    for layer in range(n):
        terms, count = [], 0
        for a, b in zip((current[0][layer], current[1][layer]),
                        (previous[0][layer], previous[1][layer])):
            if a.shape != b.shape:
                raise ValueError('KV shape mismatch')
            a, b = a.float(), b.float()
            terms.append(torch.stack(((a - b).square().sum(), a.square().sum(),
                                      b.square().sum(), (a * b).sum())))
            count += a.numel()
        sums.append(torch.stack(terms).sum(0))
        counts.append(count)
    values = torch.stack(sums).double().cpu().numpy()

    def derive(v, count):
        delta, na, nb = np.sqrt(np.maximum(v[:3], 0))
        cosine = 0. if na == nb == 0 else 1 - np.clip(v[3] / max(na * nb, EPSILON), -1, 1)
        return dict(l2=float(delta / count ** .5), relative=float(delta / (nb + EPSILON)),
                    cosine=float(cosine), elements=int(count))
    return dict(layers=[derive(v, n) for v, n in zip(values, counts)],
                aggregate=derive(values.sum(0), sum(counts)),
                sufficient_statistics=[dict(delta_squared=float(v[0]), current_squared=float(v[1]),
                                            previous_squared=float(v[2]), dot=float(v[3]), elements=int(n))
                                       for v, n in zip(values, counts)])


def distribution(values):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Expected nonempty finite scalar samples')
    return dict(count=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p25=float(np.percentile(a, 25)), p75=float(np.percentile(a, 75)),
                p90=float(np.percentile(a, 90)), p95=float(np.percentile(a, 95)), max=float(a.max()))


def rho(x, y):
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite([a, b]).all():
        raise ValueError('Invalid paired correlation samples')
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return dict(rho=None, count=len(a), reason='constant or insufficient samples')
    return dict(rho=float(spearmanr(a, b).statistic), count=len(a), reason=None)


def correlations(x, y, tasks):
    """Demean raw x and y separately within each suite/task, then Spearman.

    All transitions receive equal weight. Not partial Spearman on residualized
    ranks; tasks are not episodes. No p-values treating transitions as IID.
    """
    if len(x) != len(tasks) or len(y) != len(tasks):
        raise ValueError('Task label count mismatch')
    groups = defaultdict(list)
    for i, task in enumerate(tasks):
        groups[str(task)].append(i)
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    da, db = a.copy(), b.copy()
    per_task = {}
    for task, indices in sorted(groups.items()):
        da[indices] -= a[indices].mean()
        db[indices] -= b[indices].mean()
        per_task[task] = rho(a[indices], b[indices])
    return dict(pooled=rho(a, b), task_demeaned=rho(da, db), per_task=per_task,
                convention='Demean raw variables within suite/task, then compute Spearman with average tied ranks')
