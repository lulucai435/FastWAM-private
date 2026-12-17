"""Causal-prefix observations and functionally weighted drift diagnostics."""
import numpy as np
import torch

SEGMENTS = ((0, 4), (4, 8), (8, 32))


class PrefixObserver:
    """Read only the common prefix; optional offline stream intervention."""
    def __init__(self, patch=None):
        self.entries = {}
        self.patch = patch
        self.patch_calls = 0
        self.actual_delta = None

    def __call__(self, step, layer, before, after, residual, skip):
        if step < 2 and layer < 3:
            assert not skip, 'Required common prefix was skipped'
            self.entries[step, layer] = (after.detach().clone(), residual.detach().clone())
        if self.patch is not None and (step, layer) == (1, 2):
            assert not skip
            assert after.data_ptr() != residual.data_ptr()
            original = after.float().clone()
            after.copy_((original + self.patch.to(after.device)).to(after.dtype))
            self.actual_delta = after.float() - original
            self.patch_calls += 1

    def probe(self):
        from online_runtime import metric_tensor
        h0, r0 = zip(*(self.entries[0, l] for l in range(3)))
        h1, r1 = zip(*(self.entries[1, l] for l in range(3)))
        return metric_tensor(h0, r0, h1, r1)


def decoder_directions(rep):
    """Rows in actual hidden units, unit RMS directions, and code scale."""
    assert rep.kind == 'bsf'
    decoder = rep.model.W_dec.detach().float() * rep.scale
    assert decoder.ndim == 2 and decoder.shape[0] == 96
    rms = decoder.square().mean(-1).sqrt()
    assert torch.all(rms > 1e-10), 'Degenerate decoder direction'
    return decoder / rms[:, None], rms


def central_response(plus, minus, actual_plus, actual_minus, direction):
    """Finite difference corrected for actual BF16 displacement along a mode.

    direction is broadcast across every action token and has channel RMS 1.
    Q consequently describes this uniform-token mode, not a tokenwise Jacobian.
    """
    central = actual_plus.double() - actual_minus.double()
    u = direction.double().expand_as(central)
    coefficient = (central * u).mean() / u.square().mean()
    assert coefficient > 0 and torch.isfinite(coefficient), 'Perturbation vanished/reversed'
    off = central - coefficient * u
    denom = central.square().mean().sqrt().clamp_min(1e-16)
    derivative = (plus.double() - minus.double()).reshape(-1) / coefficient
    return derivative, dict(actual_central_projection=float(coefficient),
        actual_central_rms=float(denom), off_direction_fraction=float(off.square().mean().sqrt()/denom))


def quadratic_matrix(jacobian):
    """jacobian rows are derivatives of the 8*14 executed action values."""
    j = np.asarray(jacobian, dtype=np.float64)
    assert j.ndim == 2 and j.shape[1] == 112 and np.isfinite(j).all()
    return j @ j.T / j.shape[1]


def drift_features(probe, codes, decoder_rms, q):
    """All inputs except offline Q come from the already executed prefix."""
    result = {'feature_probe19': probe.flatten()}
    for kind, z in codes.items():
        assert z.shape == (2, 32, 96)
        d = z[1] - z[0]
        pieces = []
        for start, stop in SEGMENTS:
            part = d[start:stop]
            pieces.extend([part.mean(0), part.square().mean(0).sqrt()])
        result[f'feature_{kind}_unweighted'] = torch.cat([probe.flatten(), *pieces])
    # d_z*decoder_rms is the coefficient in the unit-RMS decoder directions.
    d = (codes['bsf'][1] - codes['bsf'][0]) * decoder_rms
    pooled = d.mean(0)
    full = (pooled @ q @ pooled).clamp_min(0).sqrt().reshape(1)
    diagonal = (pooled.square() * q.diag()).sum().clamp_min(0).sqrt().reshape(1)
    result['feature_bsf_qfull'] = torch.cat([probe.flatten(), full])
    result['feature_bsf_qdiag'] = torch.cat([probe.flatten(), diagonal])
    # Auxiliary proxy only: treats token interactions as absent and reuses a
    # uniform-token Q. Kept separate from the main matched-mode pooled metric.
    token_energy = ((d @ q) * d).sum(-1).clamp_min(0)
    token_summary = torch.stack([token_energy[a:b].mean().sqrt() for a,b in SEGMENTS])
    result['feature_bsf_qtoken_proxy'] = torch.cat([probe.flatten(), token_summary])
    return result
