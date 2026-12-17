"""ACS and BUA port, checked against pinned official BAC and paper v1."""
import numpy as np

KINDS = ('joint_attention', 'context_attention', 'ffn')


def optimal_updates(sim, count):
    # Match official OptimalCacheScheduler including first-encounter tie breaks.
    sim = np.asarray(sim, dtype=np.float64)
    n = len(sim)
    assert sim.shape == (n, n) and np.isfinite(sim).all() and 1 <= count <= n
    cost = np.zeros((n, n))
    for a in range(n):
        for b in range(a, n):
            cost[a, b] = sum(sim[a, t] for t in range(a, b + 1))
    dp = np.full((count + 1, n), -np.inf)
    path = np.zeros((count + 1, n), dtype=int)
    dp[1] = cost[0]
    for k in range(2, count + 1):
        for i in range(k - 1, n):
            for j in range(k - 2, i):
                val = dp[k - 1, j] + cost[j + 1, i]
                if val > dp[k, i]:
                    dp[k, i], path[k, i] = val, j
    steps, k, i = [], count, n - 1
    while k > 1:
        j = path[k, i]
        steps.append(int(j + 1))
        i, k = j, k - 1
    return sorted([0] + steps)


def bubbling_union(update, errors, top_k=5):
    """Top-k global L1 ranking; union all downstream FFN updates (Eq.14).

    Flattened order: layer0 JA, CA, FFN, layer1 JA, CA, FFN, ... .
    Same-layer FFN is downstream of JA/CA. Including itself is harmless.
    For k=5 this is equivalent to pinned official forward-order implementation;
    all downstream FFNs are included, so later unions add no unseen steps.
    """
    result = np.array(update, dtype=bool, copy=True)
    errors = np.asarray(errors)
    assert result.ndim == 2 and result.shape[1] % 3 == 0
    assert errors.shape == (result.shape[1],) and np.isfinite(errors).all()
    assert 0 <= top_k <= len(errors)
    selected = sorted(sorted(range(len(errors)), key=lambda b: (-errors[b], b))[:top_k])
    for b in reversed(selected):
        downstream = [j for j in range(b, result.shape[1]) if j % 3 == 2]
        if downstream:
            result[:, b] |= result[:, downstream].any(axis=1)
    assert result[0].all()
    assert np.logical_or(~update, result).all()
    return result, selected


def schedule(similarities, errors, updates, top_k):
    sim = np.asarray(similarities)
    assert sim.shape == (90, 10, 10)
    raw = np.zeros((10, 90), dtype=bool)
    for b in range(90):
        raw[optimal_updates(sim[b], updates), b] = True
    final, selected = bubbling_union(raw, errors, top_k)
    skip = ~final
    return dict(updates_before_bua=updates, top_k=top_k,
        mask=skip.tolist(), raw_mask=(~raw).tolist(), selected_blocks=selected,
        selected_names=[f'{b//3}.{KINDS[b%3]}' for b in selected],
        skipped_submodule_calls=int(skip.sum()), total_submodule_calls=900,
        skipped_by_kind={k:int(skip[:,i::3].sum()) for i,k in enumerate(KINDS)},
        updates_added_by_bua=int(final.sum()-raw.sum()))
