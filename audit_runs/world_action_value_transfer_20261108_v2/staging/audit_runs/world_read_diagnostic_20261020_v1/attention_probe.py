"""Diagnostic attention decomposition. Not an optimized inference kernel."""
import torch


def heads(x, n):
    return x.reshape(x.shape[0], x.shape[1], n, -1).transpose(1, 2)


def tokens(x):
    return x.transpose(1, 2).flatten(2)


def branch(q, k, v, mask=None):
    """FP32 reference (FP64 for tests); safe even for entirely masked rows."""
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, -torch.inf)
        else:
            scores = scores + mask
    z = torch.logsumexp(scores, dim=-1, keepdim=True)
    valid = torch.isfinite(z)
    p = torch.where(valid, (scores - torch.where(valid, z, 0)).exp(), 0)
    output = p @ v
    entropy = -(p * p.clamp_min(torch.finfo(dtype).tiny).log()).sum(-1, keepdim=True)
    return output, z, entropy


def mix(video, action, zv, za):
    total = torch.logaddexp(zv, za)
    alpha = torch.where(torch.isfinite(total), (zv - total).exp(), 0)
    beta = torch.where(torch.isfinite(total), (za - total).exp(), 0)
    return alpha * video + beta * action, alpha


def decompose(q, kv, vv, ka, va, nheads, mask=None):
    qh = heads(q, nheads)
    mv = None if mask is None else mask[..., :kv.shape[1]]
    ma = None if mask is None else mask[..., kv.shape[1]:]
    ov, zv, hv = branch(qh, heads(kv, nheads), heads(vv, nheads), mv)
    oa, za, ha = branch(qh, heads(ka, nheads), heads(va, nheads), ma)
    joint, alpha = mix(ov, oa, zv, za)
    return dict(video=ov, action=oa, video_logz=zv, action_logz=za,
                alpha=alpha, joint=joint, query=qh.float(),
                video_entropy=hv, action_entropy=ha)


MODES = ("video_fresh_alpha", "video_partition", "action_fresh_alpha",
         "attention", "layer")


def replacement(current, cached, mode):
    """Fresh-alpha modes are oracle diagnostics: video scores are recomputed."""
    if mode == "video_fresh_alpha":
        return current["alpha"] * cached["video"] + (1-current["alpha"]) * current["action"]
    if mode == "action_fresh_alpha":
        return current["alpha"] * current["video"] + (1-current["alpha"]) * cached["action"]
    if mode == "video_partition":
        # Reuse BOTH the video normalized read and its log partition function.
        return mix(cached["video"], current["action"],
                   cached["video_logz"], current["action_logz"])[0]
    if mode == "attention":
        return cached["joint"]
    raise ValueError(mode)


def perturb_native(native, current, cached, mode):
    """Add only the intervention delta; zero delta preserves native BF16 exactly.

    This deliberately computes fresh attention even on 'cached' calls. It isolates
    causal effects from kernel rounding differences and MUST NOT report speedup.
    """
    delta = replacement(current, cached, mode) - current["joint"]
    return (native.float() + tokens(delta).float()).to(native.dtype)


def temporal_metrics(values):
    """values [T,L,B,H,Q,D] or [T,L,...]; target-normalized error [L,A,T]."""
    x = values.float().reshape(values.shape[0], values.shape[1], -1).transpose(0, 1)
    norm = x.norm(dim=-1)
    dot = x @ x.transpose(-1, -2)
    cosine = dot / (norm[..., :, None] * norm[..., None, :]).clamp_min(1e-16)
    both_zero = (norm[..., :, None] < 1e-8) & (norm[..., None, :] < 1e-8)
    cosine = torch.where(both_zero, 1, cosine).clamp(-1, 1)
    # Explicit differences avoid cancellation for almost-identical activations.
    errors = torch.stack([(x[:, a:a+1] - x).norm(dim=-1)
                          for a in range(x.shape[1])], dim=1)
    return dict(cosine=cosine.numpy(), relative_l2=(errors/norm[:, None, :].clamp_min(1e-8)).numpy(),
                rmse=(errors/(x.shape[-1]**0.5)).numpy(), norm=norm.numpy())
