import numpy as np
import torch
import torch.nn.functional as F

from assign_heads import classify, discovery_states, masks, random_assignments, uniform_masks
from intervention import attention


def test_partition_local_and_rule_counts():
    m = masks()
    assert m.shape == (4, 32, 130)
    assert np.all(m[0])
    assert np.all(m[1, :, 98:]) and not np.any(m[1, :, :98])
    assert np.all(m[2, :, :98]) and not np.any(m[2, :, 98:])
    assert np.array_equal(m[3].sum(-1), 98 + np.array([3, 4] + [5]*28 + [4, 3]))
    assert np.array_equal(m[3, 0, 98:].nonzero()[0], [0, 1, 2])
    assert np.array_equal(m[3, 31, 98:].nonzero()[0], [29, 30, 31])


def test_threshold_tie_and_matched_budgets():
    m = masks()
    risk = np.full((3, 30, 24), 1.0)
    risk[1, 0, 0] = .001
    risk[2, 0, 0] = .001
    classes = classify(risk, m, .001)
    assert classes[0, 0] == 2  # VIDEO_ONLY has fewer connections than LOCAL.
    assert classes.sum() == 2
    for seed in (3407, 3408, 3409):
        random = random_assignments(classes, seed)
        assert np.array_equal(np.sort(random, axis=1), np.sort(classes, axis=1))
        assert np.array_equal(m[random].sum((1, 2, 3)), m[classes].sum((1, 2, 3)))
    uniform = uniform_masks(classes, m)
    assert np.array_equal(uniform.sum((1, 2, 3)), m[classes].sum((1, 2, 3)))
    assert np.all(uniform[:, :, np.arange(32), 98 + np.arange(32)])


def test_classifier_reads_only_discovery_episodes():
    states = [{"id": i, "key": ["suite", 0, 0, i], "phase": "discovery"} for i in range(36)]
    states += [{"id": i + 36, "key": ["suite", 0, 1, i], "phase": "validation"} for i in range(36)]
    assert [s["id"] for s in discovery_states(states)] == list(range(36))


def test_attention_preserves_head_layout_and_original_mask():
    torch.manual_seed(12)
    q = torch.randn(1, 32, 3072)
    k = torch.randn(1, 130, 3072)
    v = torch.randn(1, 130, 3072)
    original = torch.ones(32, 130, dtype=torch.bool)
    original[:, 0] = False
    full = torch.ones(24, 32, 130, dtype=torch.bool)
    actual = attention(q, k, v, original, full)
    qh = q.reshape(1, 32, 24, 128).transpose(1, 2)
    kh = k.reshape(1, 130, 24, 128).transpose(1, 2)
    vh = v.reshape(1, 130, 24, 128).transpose(1, 2)
    expected = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=original)
    assert torch.allclose(actual.reshape(1, 32, 24, 128).transpose(1, 2), expected, atol=1e-6)
    restricted = full.clone()
    restricted[3] = torch.as_tensor(masks()[1])
    changed = attention(q, k, v, original, restricted).reshape(1, 32, 24, 128)
    assert torch.equal(changed[:, :, :3], actual.reshape(1, 32, 24, 128)[:, :, :3])
    assert torch.equal(changed[:, :, 4:], actual.reshape(1, 32, 24, 128)[:, :, 4:])
    assert not torch.equal(changed[:, :, 3], actual.reshape(1, 32, 24, 128)[:, :, 3])
