"""CPU algebra checks for the observational signal; no model or GPU imports."""
import json
from pathlib import Path

import numpy as np


def branch(q, k, v, mask):
    logits = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    logits = np.where(mask, logits, -np.inf)
    valid = np.any(np.isfinite(logits), axis=-1, keepdims=True)
    maximum = np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(logits - np.where(valid, maximum, 0.0))
    normalizer = weights.sum(axis=-1, keepdims=True)
    prob = weights / np.maximum(normalizer, np.finfo(q.dtype).tiny)
    logz = np.where(valid, maximum + np.log(np.maximum(normalizer, np.finfo(q.dtype).tiny)), -np.inf)
    return prob @ v, logz, valid


def decomposition(q, kw, vw, ka, va, mask):
    nw = kw.shape[-2]
    ow, zw, valid_w = branch(q, kw, vw, mask[..., :nw])
    oa, za, valid_a = branch(q, ka, va, mask[..., nw:])
    total = np.logaddexp(zw, za)
    alpha = np.exp(zw - total)
    alpha = np.where(valid_w, alpha, 0.0)
    joint = alpha * ow + (1 - alpha) * oa
    return joint, oa, alpha * (ow - oa), valid_a


def concat_heads(value):
    return value.transpose(0, 2, 1, 3).reshape(value.shape[0], value.shape[2], -1)


def bf16_rne_as_fp32(value):
    """Emulate only BF16 round-to-nearest-even storage, not a BF16 GPU kernel."""
    bits = np.asarray(value, dtype=np.float32).copy().view(np.uint32)
    bits += np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (bits & np.uint32(0xFFFF0000)).view(np.float32)


def main():
    rng = np.random.default_rng(20261107)
    q0, q1 = [rng.normal(size=(1, 3, 8, 4)) for _ in range(2)]
    kw, vw = [rng.normal(size=(1, 3, 11, 4)) for _ in range(2)]
    ka, va = [rng.normal(size=(1, 3, 32, 4)) for _ in range(2)]
    arrays = [q0, q1, kw, vw, ka, va]
    snapshots = [v.copy() for v in arrays]
    masks = [np.ones((1, 3, 8, 43), dtype=bool), rng.random((1, 3, 8, 43)) > 0.2]
    masks.append(masks[0].copy())
    masks[-1][..., :11] = False
    residual_max = 0.0
    for mask in masks:
        joint, action, influence, valid = decomposition(q0, kw, vw, ka, va, mask)
        direct, _, _ = branch(q0, np.concatenate((kw, ka), -2), np.concatenate((vw, va), -2), mask)
        np.testing.assert_allclose(joint, direct, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(influence, joint - action, rtol=1e-12, atol=1e-12)
        assert valid.all()
        residual_max = max(residual_max, float(np.max(np.abs(joint - direct))))
    assert np.count_nonzero(influence) == 0, 'masked world must have zero influence'

    mask = masks[0]
    joint0, action0, i0, _ = decomposition(q0, kw, vw, ka, va, mask)
    joint1, action1, i1, _ = decomposition(q1, kw, vw, ka, va, mask)
    assert np.linalg.norm(i1 - i0) > 1e-4, 'fixed world can have action-conditioned change'
    fixed = decomposition(q0, kw, vw, ka, va, mask)[2]
    np.testing.assert_array_equal(fixed, i0)
    permutation = rng.permutation(kw.shape[-2])
    permuted = decomposition(q0, kw[..., permutation, :], vw[..., permutation, :], ka, va, mask)[2]
    np.testing.assert_allclose(permuted, i0, rtol=1e-12, atol=1e-12)

    weight = rng.normal(size=(7, 12))
    bias = rng.normal(size=(7,))
    gate0, gate1 = [rng.normal(size=(1, 1, 7)) for _ in range(2)]
    linear = lambda x: concat_heads(x) @ weight.T
    np.testing.assert_allclose((linear(joint1) + bias) - (linear(action1) + bias), linear(i1), atol=1e-12)
    delta = gate1 * linear(i1 - i0)
    np.testing.assert_allclose(delta, gate1 * (linear(i1) - linear(i0)), atol=1e-12)
    assert not np.allclose(delta, gate1 * linear(i1) - gate0 * linear(i0)), 'G1-frozen definition is distinct'
    opposing = np.stack((np.ones(7), -np.ones(7)))
    assert np.sqrt(np.mean(opposing ** 2)) == 1 and np.linalg.norm(opposing.mean(0)) == 0

    bad_mask = mask.copy()
    bad_mask[..., 11:] = False
    assert not decomposition(q0, kw, vw, ka, va, bad_mask)[3].any(), 'action-only ablation must be flagged invalid'
    for before, after in zip(snapshots, arrays):
        np.testing.assert_array_equal(before, after)

    errors = np.array([0.004, 0.005, 0.003])
    signed = errors[:-1] - errors[1:]
    np.testing.assert_allclose(signed, [-0.001, 0.002])
    assert signed[0] < 0
    quantized = bf16_rne_as_fp32(joint0)
    assert not np.array_equal(quantized, joint0), 'FP64 decomposition cannot claim native BF16 bit equality'
    design = json.loads((Path(__file__).parent / 'SIGNAL_DESIGN.json').read_text())
    assert design['decision']['prefix_calls'] == 33
    assert sum(row['selected'] for row in design['candidate_comparison']) == 1
    print(json.dumps(dict(status='PASS', check_groups=11, decomposition_max_abs_error=residual_max,
                         signed_gain=signed.tolist(), model_loaded=False, gpu_used=False,
                         scope='Synthetic CPU algebra only; native probe non-interference and GPU latency remain untested.'), ensure_ascii=False))


if __name__ == '__main__':
    main()
