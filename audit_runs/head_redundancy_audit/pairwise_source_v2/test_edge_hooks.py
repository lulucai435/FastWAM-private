"""Small synthetic checks for same-layer two-head KV-edge intervention."""
import sys
import types

import torch
import torch.nn.functional as F

from edge_hooks import remove_edges


def test_two_edges_and_sham():
    module = types.ModuleType('fake_mot_for_pairwise_test')

    def flash_attention(q, k, v, num_heads, ctx_mask=None):
        batch, queries, width = q.shape
        keys = k.shape[1]
        dim = width // num_heads
        output = F.scaled_dot_product_attention(
            q.reshape(batch, queries, num_heads, dim).transpose(1, 2),
            k.reshape(batch, keys, num_heads, dim).transpose(1, 2),
            v.reshape(batch, keys, num_heads, dim).transpose(1, 2),
            attn_mask=ctx_mask[None, None],
        )
        return output.transpose(1, 2).reshape(batch, queries, width)

    module.flash_attention = flash_attention
    sys.modules[module.__name__] = module

    class FakeMoT:
        num_layers = 2
        num_heads = 2

    FakeMoT.__module__ = module.__name__

    class FakeModel:
        def __init__(self):
            self.mot = FakeMoT()
            generator = torch.Generator().manual_seed(8821)
            self.q = torch.randn((2, 1, 2, 4), generator=generator)
            self.k = torch.randn((2, 1, 4, 4), generator=generator)
            self.v = torch.randn((2, 1, 4, 4), generator=generator)
            self.mask = torch.ones((2, 4), dtype=torch.bool)

        def _denoise_action_with_video_cache(self):
            return torch.stack([
                module.flash_attention(self.q[layer], self.k[layer], self.v[layer],
                                       num_heads=2, ctx_mask=self.mask)
                for layer in range(2)
            ])

    model = FakeModel()
    baseline = model._denoise_action_with_video_cache()
    with remove_edges(model, [(0, 0, 'sham')]) as calls:
        sham = model._denoise_action_with_video_cache()
    assert calls == {(0, 0): 1}
    assert torch.allclose(sham, baseline, atol=1e-7, rtol=0)
    with remove_edges(model, [(0, 0, 'video')]):
        single_i = model._denoise_action_with_video_cache()
    with remove_edges(model, [(0, 1, 'action')]):
        single_j = model._denoise_action_with_video_cache()
    with remove_edges(model, [(0, 0, 'video'), (0, 1, 'action')]) as calls:
        joint = model._denoise_action_with_video_cache()
    assert calls == {(0, 0): 1, (0, 1): 1}
    assert torch.equal(single_i[0, :, :, 2:], baseline[0, :, :, 2:])
    assert torch.equal(single_j[0, :, :, :2], baseline[0, :, :, :2])
    assert torch.equal(joint[0, :, :, :2], single_i[0, :, :, :2])
    assert torch.equal(joint[0, :, :, 2:], single_j[0, :, :, 2:])
    assert torch.equal(joint[1], baseline[1])
    assert module.flash_attention is flash_attention
    assert '_denoise_action_with_video_cache' not in model.__dict__
    del sys.modules[module.__name__]


if __name__ == '__main__':
    test_two_edges_and_sham()
