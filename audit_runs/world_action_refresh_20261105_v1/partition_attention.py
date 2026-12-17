"""Inference-only branch cache. No full fresh world attention on cache hits.

Tensors use [B,S,H*D], matching FastWAM. The flash backend only supports
all-visible attention, which must be established before entering this kernel.
"""
import torch
import torch.nn.functional as F


def heads(x, nheads):
    return x.unflatten(-1, (nheads, -1)).transpose(1, 2)


def tokens(x):
    return x.transpose(1, 2).flatten(2)


def reference_branch(q, k, v):
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    scores = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -.5
    z = scores.logsumexp(-1)
    return (scores - z.unsqueeze(-1)).exp() @ v, z


def flash_branch(q, k, v):
    # Private, version-sensitive API: runner records actual schema and gates math.
    out = torch.ops.aten._scaled_dot_product_flash_attention.default(q, k, v)
    return out[0], out[1][..., :q.shape[-2]]


def merge(ov, zv, oa, za, dtype):
    total = torch.logaddexp(zv, za)
    a = (zv - total).exp().unsqueeze(-1)
    b = (za - total).exp().unsqueeze(-1)
    return (a * ov.float() + b * oa.float()).to(dtype) if dtype != torch.float64 else a * ov + b * oa


class AttentionSequence:
    """10 steps for one layer; cache is reset for every invocation.

    Return every output to keep compiler/graph measurement from pruning work.
    Stack is included for all arms, with cache data kept on-device.
    """
    def __init__(self, mode, refresh, nheads=24, backend='flash', count=False):
        assert mode in ('native_joint', 'joint_no_mask', 'fresh_split', 'world_cache', 'attention_cache')
        assert refresh and refresh[0]
        self.mode, self.refresh, self.nheads = mode, tuple(refresh), nheads
        self.branch = flash_branch if backend == 'flash' else reference_branch
        self.count = count
        self.counts = {}

    def mark(self, name):
        if self.count:
            self.counts[name] = self.counts.get(name, 0) + 1

    def __call__(self, queries, world_k, world_v, action_k, action_v, all_true_mask):
        self.counts = {} if self.count else self.counts
        ov = zv = cached_joint = None
        kh, vh = heads(world_k, self.nheads), heads(world_v, self.nheads)
        results = []
        for step, fresh in enumerate(self.refresh):
            q = heads(queries[step], self.nheads)
            k, v = action_k[step], action_v[step]
            if self.mode in ('native_joint', 'joint_no_mask') or (self.mode == 'attention_cache' and fresh):
                self.mark('joint')
                mask = None if self.mode == 'joint_no_mask' else all_true_mask
                mixed = F.scaled_dot_product_attention(q,
                    heads(torch.cat((world_k, k), dim=1), self.nheads),
                    heads(torch.cat((world_v, v), dim=1), self.nheads), attn_mask=mask)
                cached_joint = mixed
            elif self.mode == 'attention_cache':
                self.mark('attention_cache_hit')
                mixed = cached_joint
            else:
                if fresh or self.mode == 'fresh_split':
                    self.mark('world')
                    ov, zv = self.branch(q, kh, vh)
                else:
                    self.mark('world_cache_hit')
                self.mark('action')
                oa, za = self.branch(q, heads(k, self.nheads), heads(v, self.nheads))
                mixed = merge(ov, zv, oa, za, queries.dtype)
            results.append(tokens(mixed))
        return torch.stack(results)
