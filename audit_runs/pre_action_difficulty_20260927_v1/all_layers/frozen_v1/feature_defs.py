"""Six prespecified current Video-DiT features and two old-tail controls."""
import numpy as np

PRIMARY = ('token_dispersion', 'cosine_dispersion', 'token_norm_mean',
           'token_norm_std', 'token_norm_cv', 'participation_rank')
CONTROLS = ('old_tail_first_variation', 'old_tail_second_variation')


def current_features(tokens):
    h = np.asarray(tokens, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] < 2 or h.shape[1] < 1 or not np.isfinite(h).all():
        raise ValueError('Expected finite spatial token matrix with >=2 tokens')
    centered = h-h.mean(axis=0)
    norms = np.linalg.norm(h, axis=1)
    mean, std = float(norms.mean()), float(norms.std())
    # A zero token has zero unit vector. Pair distances involving it are1;
    # this convention is recorded and any real zero-token occurrence flagged.
    unit = np.divide(h, norms[:, None], out=np.zeros_like(h), where=norms[:, None] > 0)
    summed = unit.sum(axis=0)
    off_diagonal_dot = float(summed @ summed - np.square(unit).sum())
    cosine = 1. - off_diagonal_dot / (len(h)*(len(h)-1))
    gram = centered @ centered.T
    energy = float(np.trace(gram))
    squared_energy = float(np.square(gram).sum())
    rank = energy*energy/squared_energy if squared_energy > 0 else 0.
    values = np.array([h.std(axis=0).mean(), cosine, mean, std,
                       std/mean if mean > 0 else 0., rank], dtype=np.float64)
    assert np.isfinite(values).all()
    return values, dict(zero_tokens=int((norms == 0).sum()), zero_centered_energy=energy == 0)


def old_tail_controls(tail):
    tail = np.asarray(tail, dtype=np.float64)
    if tail.shape != (16, 7) or not np.isfinite(tail).all():
        raise ValueError('Expected finite normalized16x7 prior tail')
    return np.array([np.linalg.norm(np.diff(tail, n=order, axis=0), axis=1).mean()
                     for order in (1, 2)], dtype=np.float64)
