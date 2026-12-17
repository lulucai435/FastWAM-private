"""Training-free FastWAM Action->Video KV selection prototypes (A/B).

Inputs match FastWAM MoT._build_expert_attention_io: [B, S, H*D] after
q/k normalization and RoPE. No video-prefill pruning is performed.

A: head-specific K/V cosine-distance farthest-first coverage.
B: head-specific calibration-query prototypes vs current Video K.

These are experimental baselines, not proven action-relevance or safe pruning.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F


def _heads(x: torch.Tensor, nheads: int) -> torch.Tensor:
    """[B,S,H*D] -> [B,H,S,D] preserving head order."""
    if x.ndim != 3 or x.shape[-1] % nheads:
        raise ValueError(f"Expected [B,S,H*D] divisible by {nheads}, got {tuple(x.shape)}")
    b, s, _ = x.shape
    return x.reshape(b, s, nheads, -1).transpose(1, 2)


def _flat(x: torch.Tensor) -> torch.Tensor:
    """[B,H,S,D] -> [B,S,H*D]."""
    return x.transpose(1, 2).contiguous().flatten(2)


def _validate_cache(cache_k: Sequence[torch.Tensor], cache_v: Sequence[torch.Tensor], heads: int):
    if not cache_k or len(cache_k) != len(cache_v):
        raise ValueError("cache_k/cache_v must contain equally many nonempty layers")
    for l, (k, v) in enumerate(zip(cache_k, cache_v)):
        if k.shape != v.shape or k.ndim != 3 or k.shape[-1] % heads:
            raise ValueError(f"Video K/V invalid at layer {l}: {tuple(k.shape)}, {tuple(v.shape)}")


def _diversity_distance(k: torch.Tensor, v: torch.Tensor, alpha: float) -> torch.Tensor:
    """K/V: [B,H,S,D], returns [B,H,S,S] float32 symmetric distance."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    k = F.normalize(k.float(), dim=-1, eps=1e-8)
    v = F.normalize(v.float(), dim=-1, eps=1e-8)
    sim_k = k @ k.transpose(-1, -2)
    sim_v = v @ v.transpose(-1, -2)
    # Unnormalized norms, softmax normalization and RoPE may affect real redundancy.
    distance = alpha * (1 - sim_k) + (1 - alpha) * (1 - sim_v)
    return distance.clamp_min(0)


def _farthest_first(distance: torch.Tensor, keep: int) -> torch.Tensor:
    """Medoid seed then max-min coverage. [B,H,S,S] -> [B,H,keep] indices.

    Initial medoid avoids selecting an extreme outlier as the first point.
    Greedy selection is NOT claimed to be the exact ToDRE algorithm.
    """
    if distance.ndim != 4 or distance.shape[-1] != distance.shape[-2]:
        raise ValueError("distance must be [B,H,S,S]")
    b, h, s, _ = distance.shape
    if not 1 <= keep <= s:
        raise ValueError("keep must satisfy 1 <= keep <= sequence length")
    first = distance.sum(-1).argmin(-1)  # medoid
    selected = first.unsqueeze(-1)
    closest = distance.gather(-2, first[..., None, None].expand(b,h,1,s)).squeeze(-2)
    used = torch.zeros((b,h,s), device=distance.device, dtype=torch.bool)
    used.scatter_(-1, selected, True)
    for _ in range(1, keep):
        next_idx = closest.masked_fill(used, -float('inf')).argmax(-1)
        selected = torch.cat([selected, next_idx[..., None]], dim=-1)
        used.scatter_(-1, next_idx[..., None], True)
        next_dist = distance.gather(-2, next_idx[..., None, None].expand(b,h,1,s)).squeeze(-2)
        closest = torch.minimum(closest, next_dist)
    return selected.sort(dim=-1).values


def a_diversity(k: torch.Tensor, v: torch.Tensor, nheads: int, keep: int,
                alpha: float = .5, shared: bool = False) -> torch.Tensor:
    """Select video token indices [B,H,K] without using Action Q.

    shared=True averages pairwise distances across heads in the *same layer*
    to choose one set of indices, avoiding illegal cross-head dot products.
    """
    d = _diversity_distance(_heads(k, nheads), _heads(v, nheads), alpha)
    if shared:
        idx = _farthest_first(d.mean(dim=1, keepdim=True), keep)
        return idx.expand(-1, nheads, -1).contiguous()
    return _farthest_first(d, keep)


def b_prototype(k: torch.Tensor, prototypes: torch.Tensor, nheads: int,
                keep: int, shared: bool = False) -> torch.Tensor:
    """[H,R,D] post-RoPE calibration Action-Q prototypes vs current Video K.

    Scores = mean over prototype-conditional softmax(Video logits). This is a
    ranking proxy, NOT the action-vs-video mixture attention probability.
    """
    kh = _heads(k, nheads).float()
    b, h, s, d = kh.shape
    if prototypes.ndim != 3 or prototypes.shape[0] != h or prototypes.shape[2] != d:
        raise ValueError(f"prototypes expected [{h},R,{d}], got {tuple(prototypes.shape)}")
    if not 1 <= keep <= s:
        raise ValueError("keep must be between 1 and video token count")
    q = prototypes.to(device=k.device, dtype=torch.float32)
    logits = torch.einsum('hrd,bhsd->bhrs', q, kh) / math.sqrt(d)
    scores = logits.softmax(dim=-1).mean(dim=2)  # [B,H,S]
    if shared:
        idx = scores.mean(dim=1, keepdim=True).topk(keep, dim=-1).indices
        return idx.expand(-1, h, -1).sort(dim=-1).values.contiguous()
    return scores.topk(keep, dim=-1).indices.sort(dim=-1).values


class QueryPrototypeCollector:
    """Calibrate by observing per-layer post-RoPE Action Q during *dense* passes.

    Sampling is position- and call-uniform, with a bounded reservoir per layer;
    only attach to calibration tasks/states with torch.compile DISABLED.
    The reservoir is shared across heads for matched selected state/step/position.
    """
    def __init__(self, num_layers: int, heads: int, max_samples: int = 256,
                 samples_per_call: int = 4, seed: int = 3407):
        if max_samples < 4 or samples_per_call < 1:
            raise ValueError("Need >=4 reservoir samples and >=1 position per call")
        self.num_layers, self.heads = num_layers, heads
        self.max_samples, self.samples_per_call = max_samples, samples_per_call
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.samples: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
        self.seen = [0 for _ in range(num_layers)]

    @torch.no_grad()
    def add(self, layer_idx: int, q_action: torch.Tensor):
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(layer_idx)
        q = _heads(q_action.detach(), self.heads)
        b, h, sa, d = q.shape
        count = min(sa, self.samples_per_call)
        positions = torch.randperm(sa, generator=self.generator)[:count]
        # [B*count, H, D] samples from native post-RoPE coordinates.
        chosen = q[:, :, positions.to(q.device), :].permute(0,2,1,3).reshape(-1,h,d)
        chosen = chosen.to(device='cpu', dtype=torch.float16)
        bucket = self.samples[layer_idx]
        for sample in chosen.unbind(0):
            seen = self.seen[layer_idx]
            if seen < self.max_samples:
                bucket.append(sample.clone())
            else:
                slot = int(torch.randint(0, seen+1, (1,), generator=self.generator).item())
                if slot < self.max_samples:
                    bucket[slot] = sample.clone()
            self.seen[layer_idx] += 1

    @torch.no_grad()
    def fit(self, n_prototypes: int = 4, iterations: int = 10) -> torch.Tensor:
        """Return [L,H,R,D] float32 prototypes via per-head deterministic k-means."""
        if n_prototypes < 1 or iterations < 1:
            raise ValueError('n_prototypes and iterations must be positive')
        results = []
        for layer_idx, layer_samples in enumerate(self.samples):
            if len(layer_samples) < n_prototypes:
                raise ValueError(f"Not enough calibration queries in layer {layer_idx}")
            x = torch.stack(layer_samples, 0).float()  # [M,H,D]
            m, h, d = x.shape
            centers = []
            for hi in range(h):
                xs = x[:,hi,:]
                # Deterministic farthest-point seeding in raw Q space; preserves norms.
                start = int(torch.linalg.vector_norm(xs-xs.mean(0),dim=-1).argmin().item())
                inds = [start]
                mdist = ((xs-xs[start])**2).sum(-1)
                for _ in range(1,n_prototypes):
                    nxt = mdist.argmax().item()
                    inds.append(int(nxt))
                    mdist = torch.minimum(mdist, ((xs-xs[nxt])**2).sum(-1))
                c = xs[inds].clone()
                for _ in range(iterations):
                    assign = torch.cdist(xs, c).argmin(-1)
                    for ri in range(n_prototypes):
                        member = xs[assign==ri]
                        if len(member):
                            c[ri] = member.mean(dim=0)
                centers.append(c)
            results.append(torch.stack(centers, 0))
        return torch.stack(results, 0)

    def metadata(self) -> dict:
        return {'format_version':1, 'num_layers':self.num_layers,'heads':self.heads,
                'seen_per_layer':list(self.seen), 'max_samples':self.max_samples,
                'samples_per_call':self.samples_per_call,
                'query_space':'post_norm_post_rope'}


@dataclass
class HeadKVSelector:
    """Use once after prefill, then reuse selected indices across all denoising steps."""
    mode: str = 'A'  # A | B | A_shared | B_shared | random | full
    keep: int = 49
    num_heads: int = 24
    alpha: float = .5
    prototypes: Optional[torch.Tensor] = None  # [L,H,R,D]
    seed: int = 3407

    def __post_init__(self):
        self.indices: Optional[list[torch.Tensor]] = None

    @torch.no_grad()
    def prepare(self, video_k: Sequence[torch.Tensor], video_v: Sequence[torch.Tensor]):
        _validate_cache(video_k, video_v, self.num_heads)
        gen = torch.Generator(device='cpu').manual_seed(self.seed)
        indices = []
        for l,(k,v) in enumerate(zip(video_k,video_v)):
            b,s,proj = k.shape
            if not 1 <= self.keep <= s:
                raise ValueError(f"keep={self.keep} invalid at layer {l}, Sv={s}")
            if self.mode=='full':
                inds = torch.arange(s,device=k.device).view(1,1,s).expand(b,self.num_heads,s)
            elif self.mode.startswith('A'):
                inds = a_diversity(k,v,self.num_heads,self.keep,alpha=self.alpha,shared=self.mode=='A_shared')
            elif self.mode.startswith('B'):
                if self.prototypes is None or self.prototypes.shape[0]!=len(video_k):
                    raise ValueError('B requires [L,H,R,D] calibration prototypes')
                inds = b_prototype(k,self.prototypes[l],self.num_heads,self.keep,shared=self.mode=='B_shared')
            elif self.mode=='random':
                x=torch.rand((b,self.num_heads,s),generator=gen)
                inds=x.topk(self.keep,dim=-1).indices.sort(dim=-1).values.to(k.device)
            else:
                raise ValueError(f"Unknown mode: {self.mode}")
            indices.append(inds)
        self.indices=indices
        return indices

    def attend(self, layer_idx: int, q_action: torch.Tensor, k_action: torch.Tensor,
               v_action: torch.Tensor, k_video: torch.Tensor, v_video: torch.Tensor,
               attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Eager sparse *logical* SDPA. Full action K/V preserved.

        Useful for causal fidelity audit. Do not assume speedup until compiled
        inference and selector + gather overhead are benchmarked separately.
        """
        if self.indices is None:
            raise RuntimeError('Call prepare() after Video prefill, before Action denoising')
        idx = self.indices[layer_idx]
        qh = _heads(q_action,self.num_heads)
        kh_a = _heads(k_action,self.num_heads)
        vh_a = _heads(v_action,self.num_heads)
        kh_v = _heads(k_video,self.num_heads)
        vh_v = _heads(v_video,self.num_heads)
        b,h,sa,d=qh.shape
        sv=kh_v.shape[-2]
        if idx.shape[:2]!=(b,h) or idx.dtype != torch.long:
            raise ValueError(f'Invalid selection index: {idx.shape}')
        kept=idx.shape[-1]
        gather_idx=idx.unsqueeze(-1).expand(-1,-1,-1,d)
        kh=torch.cat((kh_v.gather(2,gather_idx),kh_a),dim=2)
        vh=torch.cat((vh_v.gather(2,gather_idx),vh_a),dim=2)
        pruned_mask=None
        if attention_mask is not None:
            # Supported [Sa,Sv+Sa], [B,Sa,Sv+Sa], [B,H,Sa,Sv+Sa]
            m=attention_mask.to(device=q_action.device)
            if m.ndim==2: m=m[None,None]
            elif m.ndim==3: m=m[:,None]
            if m.ndim!=4 or m.shape[-2:]!=(sa,sv+sa):
                raise ValueError(f'Unexpected attention_mask {tuple(attention_mask.shape)}')
            m=m.expand(b,h,sa,sv+sa)
            vi=m[...,:sv].gather(-1,idx[:,:,None,:].expand(b,h,sa,kept))
            pruned_mask=torch.cat((vi,m[...,sv:]),dim=-1)
        out=F.scaled_dot_product_attention(qh,kh,vh,attn_mask=pruned_mask)
        return _flat(out)


def save_prototypes(path: str|Path, p: torch.Tensor, collector: QueryPrototypeCollector):
    torch.save({'prototypes':p.cpu(),'metadata':collector.metadata()},path)


def load_prototypes(path: str|Path) -> tuple[torch.Tensor,dict]:
    raw=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(raw,dict) or 'prototypes' not in raw:
        raise ValueError('Missing prototypes')
    if raw.get('metadata',{}).get('query_space')!='post_norm_post_rope':
        raise ValueError('Only post-norm/post-RoPE Action Q supported')
    return raw['prototypes'],raw['metadata']
