"""Native FastWAM math plus opt-in observational or additive interventions."""
import torch
from attention_probe import decompose, heads, tokens, perturb_native


class ProbeLoop:
    def __init__(self, model, mode=None, mask=None, collect=False):
        self.model, self.mode, self.mask, self.collect = model, mode, mask, collect
        self.active_layers = ({l for row in mask for l, skip in enumerate(row) if skip}
                              if mask is not None else set())
        self.records = {}
        self.local = []

    @torch.inference_mode()
    def __call__(self, latents, context, context_mask, vk, vv, mask, ts, ds):
        from fastwam.models.wan22.mot import flash_attention
        from fastwam.models.wan22.wan_video_dit import modulate
        mot, expert = self.model.mot, self.model.action_expert
        # Every call starts empty: no reuse across inputs, including repeated calls.
        cache = [None] * mot.num_layers
        self.records, self.local = {}, []
        latents = latents.clone()
        for step, (t, delta) in enumerate(zip(ts, ds)):
            timestep = t.unsqueeze(0).to(dtype=latents.dtype, device=latents.device)
            x, _t, t_mod, ctx, ctx_mask, freqs = expert.prepare(
                action_tokens=latents, timestep=timestep, context=context, context_mask=context_mask)
            for layer, block in enumerate(expert.blocks):
                before = x
                skip = self.mask is not None and bool(self.mask[step][layer])
                if skip and cache[layer] is None:
                    raise ValueError("Cache read before first refresh")
                if skip and self.mode == "layer":
                    x = x + cache[layer]["residual"]
                    continue
                q, k, v, residual, gate, shift, scale, mgate, _ = mot._build_expert_attention_io(
                    expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod)
                native = flash_attention(q=q, k=torch.cat([vk[layer], k], 1),
                    v=torch.cat([vv[layer], v], 1), num_heads=mot.num_heads, ctx_mask=mask)
                parts = None
                if self.collect or (self.mode not in (None, "layer") and layer in self.active_layers):
                    parts = decompose(q, vk[layer], vv[layer], k, v, mot.num_heads, mask)
                mixed = native
                if skip:
                    assert self.mode is not None and parts is not None
                    mixed = perturb_native(native, parts, cache[layer], self.mode)
                    d = (mixed.float()-native.float())
                    self.local.append(dict(step=step, layer=layer,
                        mixed_rmse=float(d.square().mean().sqrt()),
                        mixed_relative_l2=float(d.norm()/native.float().norm().clamp_min(1e-8))))
                # Preserve exact native ordering, casts, gates and context attention.
                attn_out = block.gate(residual, gate, block.self_attn.o(mixed))
                ctx_out = attn_out + block.cross_attn(
                    block.norm3(attn_out), ctx, ctx_mask=ctx_mask.unsqueeze(1))
                mlp_input = modulate(block.norm2(ctx_out), shift, scale)
                x = block.gate(ctx_out, mgate, block.ffn(mlp_input))
                if self.collect:
                    values = {key: parts[key] for key in
                              ("video", "action", "alpha", "query", "joint",
                               "video_entropy", "action_entropy")}
                    values.update(video_weighted=parts["alpha"]*parts["video"],
                                  action_weighted=(1-parts["alpha"])*parts["action"],
                                  residual=x-before, ffn_residual=x-ctx_out,
                                  attention_gate=gate, ffn_gate=mgate)
                    self.records[step, layer] = {
                        key: value.detach().float().cpu() for key, value in values.items()}
                    d = tokens(parts["joint"]).float() - native.float()
                    self.local.append(dict(step=step, layer=layer,
                        reconstruction_rmse=float(d.square().mean().sqrt()),
                        reconstruction_relative_l2=float(d.norm()/native.float().norm().clamp_min(1e-8))))
                if not skip:
                    cache[layer] = {"residual": (x-before).clone()}
                    if parts is not None:
                        cache[layer].update({key: parts[key].clone() for key in
                                             ("video", "action", "video_logz", "joint")})
            pred = expert.post(x)
            latents = self.model.infer_action_scheduler.step(pred, delta, latents)
        return latents

    def stacked(self):
        assert len(self.records) == 300
        return {key: torch.stack([torch.stack([self.records[t,l][key]
                 for l in range(30)]) for t in range(10)])
                for key in self.records[0,0]}
