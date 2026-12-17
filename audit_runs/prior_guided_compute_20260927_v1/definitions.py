"""Pure CPU definitions fixed before any prior-guided candidate results."""
import numpy as np

NS = tuple(range(1, 11))
DELTAS = (.01, .005, .02, .04)


def prior_initialization(previous_action, epsilon, n):
    previous_action = np.asarray(previous_action, dtype=np.float32)
    epsilon = np.asarray(epsilon, dtype=np.float32)
    if previous_action.shape != (32, 7) or epsilon.shape != (32, 7):
        raise ValueError('Expected H32/D7 normalized arrays')
    if not np.isfinite(previous_action).all() or not np.isfinite(epsilon).all():
        raise ValueError('Nonfinite prior/noise')
    if n not in NS:
        raise ValueError('N must be 1,...,10')
    if n == 10:
        return epsilon.copy()
    u = n / 10.
    initial = epsilon.copy()
    initial[:16] = (1. - u) * previous_action[16:32] + u * epsilon[:16]
    return initial


def action_errors(actions):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != (10, 32, 7) or not np.isfinite(actions).all():
        raise ValueError('Expected ten finite normalized action chunks')
    difference = actions[:, :16] - actions[9:10, :16]
    errors = np.sqrt(np.mean(difference ** 2, axis=(1, 2)))
    assert errors[-1] == 0
    return errors


def oracle_labels(errors, delta):
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 2 or errors.shape[1] != 10 or not np.isfinite(errors).all():
        raise ValueError('Expected finite state-by-ten error curves')
    if np.any(errors < 0) or np.any(errors[:, -1] != 0) or delta <= 0:
        raise ValueError('Invalid errors/reference/threshold')
    suffix_max = np.maximum.accumulate(errors[:, ::-1], axis=1)[:, ::-1]
    conservative = np.argmax(suffix_max < delta, axis=1) + 1
    first_hit = np.argmax(errors < delta, axis=1) + 1
    return conservative, first_hit


def signal_bins(signal):
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not len(signal) or not np.isfinite(signal).all():
        raise ValueError('Expected finite nonempty scalar scores')
    edges = np.quantile(signal, [.2, .4, .6, .8])
    # Equal scores stay together. Empty bins remain explicit when edges coincide.
    return edges, np.searchsorted(edges, signal, side='right')


def nonmonotonicity(errors):
    errors = np.asarray(errors, dtype=np.float64)
    oracle_labels(errors, .01)  # validate shape, values and fresh-reference column
    rises = np.diff(errors, axis=1)
    maximum = np.maximum(rises.max(axis=1), 0.)
    result = {}
    for name, tolerance in [('strict', 0.), ('above_1e-6', 1e-6)]:
        increasing = rises > tolerance
        result[name] = dict(tolerance=tolerance,
            curves=int(increasing.any(axis=1).sum()),
            fraction=float(increasing.any(axis=1).mean()),
            adjacent_increases=int(increasing.sum()))
    result['max_upward_jump'] = dict(mean=float(maximum.mean()), median=float(np.median(maximum)),
        p95=float(np.quantile(maximum, .95)), maximum=float(maximum.max()))
    return result
