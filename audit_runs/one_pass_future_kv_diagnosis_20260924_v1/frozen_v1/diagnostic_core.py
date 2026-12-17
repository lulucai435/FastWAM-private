"""Observational instrumentation only; production source remains frozen."""
import torch
from torch import nn
from fastwam.models.wan22.wan_video_dit import flash_attention, modulate, rope_apply


class InstrumentedPrefill(nn.Module):
    def __init__(self, mot):
        super().__init__()
        self.mot = mot

    def forward(self, video_tokens, video_freqs, video_t_mod, video_context,
                video_context_mask, video_attention_mask):
        expert = self.mot.mixtures['video']
        x = video_tokens
        keys, values, stages = [], [], {}
        for i, block in enumerate(expert.blocks):
            if i >= 2:
                q, k, v, residual, gm, sm, cm, gf, _ = self.mot._build_expert_attention_io(
                    expert, block, x, video_freqs, video_t_mod)
                mixed = flash_attention(q, k, v, self.mot.num_heads, video_attention_mask)
                x = self.mot._apply_expert_post_block_tensor(
                    block, residual, mixed, gm, sm, cm, gf, video_context, video_context_mask)
            else:
                prefix = f'{i:02d}.'
                stages[prefix + 'input'] = x
                shift, scale, gm, sm, cm, gf = self.mot._split_modulation(block, video_t_mod)
                stages[prefix + 'shift_msa'] = shift
                stages[prefix + 'scale_msa'] = scale
                normalized = block.norm1(x)
                stages[prefix + 'norm1'] = normalized
                attn_input = modulate(normalized, shift, scale)
                stages[prefix + 'attn_input'] = attn_input
                qr, kr, v = block.self_attn.q(attn_input), block.self_attn.k(attn_input), block.self_attn.v(attn_input)
                stages[prefix + 'q_raw'], stages[prefix + 'k_raw'], stages[prefix + 'v'] = qr, kr, v
                qn, kn = block.self_attn.norm_q(qr), block.self_attn.norm_k(kr)
                stages[prefix + 'q_norm'], stages[prefix + 'k_norm'] = qn, kn
                q, k = rope_apply(qn, video_freqs, block.num_heads), rope_apply(kn, video_freqs, block.num_heads)
                stages[prefix + 'q_rope'], stages[prefix + 'k_rope'] = q, k
                mixed = flash_attention(q, k, v, self.mot.num_heads, video_attention_mask)
                stages[prefix + 'self_attention'] = mixed
                projected = block.self_attn.o(mixed)
                stages[prefix + 'self_projection'] = projected
                x = block.gate(x, gm, projected)
                stages[prefix + 'self_residual'] = x
                norm3 = block.norm3(x)
                stages[prefix + 'norm3'] = norm3
                cross = block.cross_attn
                cqr = cross.q(norm3)
                stages[prefix + 'cross_q_raw'] = cqr
                cq = cross.norm_q(cqr)
                stages[prefix + 'cross_q_norm'] = cq
                ck, cv = cross.norm_k(cross.k(video_context)), cross.v(video_context)
                ca = flash_attention(cq, ck, cv, cross.num_heads, video_context_mask.unsqueeze(1))
                stages[prefix + 'cross_attention'] = ca
                co = cross.o(ca)
                stages[prefix + 'cross_projection'] = co
                x = x + co
                stages[prefix + 'cross_residual'] = x
                norm2 = block.norm2(x)
                stages[prefix + 'norm2'] = norm2
                mlp_input = modulate(norm2, sm, cm)
                stages[prefix + 'mlp_input'] = mlp_input
                ff0 = block.ffn[0](mlp_input)
                stages[prefix + 'ffn_linear1'] = ff0
                ff1 = block.ffn[1](ff0)
                stages[prefix + 'ffn_gelu'] = ff1
                ff2 = block.ffn[2](ff1)
                stages[prefix + 'ffn_linear2'] = ff2
                x = block.gate(x, gf, ff2)
                stages[prefix + 'output'] = x
            keys.append(k)
            values.append(v)
        return keys, values, stages


def difference(a, b):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    assert a.shape == b.shape
    delta = a - b
    return dict(exact=torch.equal(a, b), changed_elements=int((a != b).sum()),
                finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
                relative_l2=float(delta.norm() / b.norm().clamp_min(1e-12)),
                max_abs=float(delta.abs().max()), rmse=float(delta.square().mean().sqrt()))


def compare_caches(a, b, tpf):
    return [dict(layer=i, **{name: difference(x[i][:, :tpf], y[i][:, :tpf])
                           for name, x, y in [('k', a[0], b[0]), ('v', a[1], b[1])]})
            for i in range(len(a[0]))]


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [cpu_tree(v) for v in value]
    return value


def caches_exact(rows):
    return all(r[k]['exact'] for r in rows for k in ('k', 'v'))
