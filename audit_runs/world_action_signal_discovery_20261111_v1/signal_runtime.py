"""World-read changes resolved into action directions before any candidate suffix.

The action head is linear. Its projection is exact for a hidden displacement
if later residuals are held fixed. The attention displacement omits nonlinear
downstream responses, so this is a local readout, NOT a suffix Jacobian or bound.
"""
import torch
import torch.nn.functional as F

ARMS = tuple(i for i in range(14) if i not in (6, 13))


def action_projection(difference, gate, attention_weight, head_weight, sigma):
    hidden = F.linear(difference.float(), attention_weight.float()) * gate.float()
    action = -sigma * F.linear(hidden, head_weight.float())
    return hidden, action


def action_summary(action):
    """Four prespecified scalars; no learned combination or future actions."""
    a = action.float()[0, :8]
    return torch.stack((a.square().mean().sqrt(), a.square().mean(-1).sqrt().max(),
                        a[:, [6, 13]].abs().max(), a[:, ARMS].square().mean(-1).sqrt().max()))


def hidden_summary(hidden, residual):
    a = hidden.float().square().mean(-1).sqrt().flatten()
    b = residual.float().square().mean(-1).sqrt().flatten().clamp_min(1e-8)
    return torch.stack((a.mean(), a.max(), (a / b).mean(), (a / b).max()))


def cached_clean(model, state, args):
    # Finish this denoising step with existing residuals; no fresh layer call.
    x = state[1]
    for residual in state[6][3:]: x = x + residual
    sigma = args[6][1].float() / float(model.infer_action_scheduler.num_train_timesteps)
    return state[0].float() - sigma * model.action_expert.post(x).float()


class SignalProbe:
    def __init__(self, model):
        self.model = model
        assert isinstance(model.action_expert.head, torch.nn.Linear)
        self.ow = model.action_expert.blocks[2].self_attn.o.weight.detach().float().clone()
        self.hw = model.action_expert.head.weight.detach().float().clone()
        assert self.hw.shape[0] == 14 and self.hw.shape[1] == self.ow.shape[0]
        self.history = None

    def reset(self): self.history = None

    def commit(self, state, args, chosen_action):
        # Owned copies survive the next prefix/video CUDA Graph replay.
        self.history = dict(k=args[3][2].detach().clone(), v=args[4][2].detach().clone(),
                            mask=args[5][..., :8, :].detach().clone(),
                            action=chosen_action.detach().float().clone())

    def __call__(self, state, args, use_current_as_history=False):
        from fastwam.models.wan22.mot import flash_attention
        cap = state[7]; q0, k0, v0, _j0, q1, k1, v1, _j1, gate, residual, action_mask = cap
        kw, vw = args[3][2], args[4][2]
        mask = args[5][..., :8, :]
        def read(q, ka, va, k, v):
            return flash_attention(q=q.contiguous(), k=torch.cat((k, ka), 1).contiguous(),
                v=torch.cat((v, va), 1).contiguous(), num_heads=self.model.mot.num_heads, ctx_mask=mask.contiguous())
        def action_only(q, k, v):
            return flash_attention(q=q.contiguous(), k=k.contiguous(), v=v.contiguous(),
                num_heads=self.model.mot.num_heads, ctx_mask=action_mask.contiguous())
        # All attention calls use matched eight-query layouts.
        now = read(q1, k1, v1, kw, vw)
        first = read(q0, k0, v0, kw, vw)
        world0 = first.float() - action_only(q0, k0, v0).float()
        world1 = now.float() - action_only(q1, k1, v1).float()
        sigma = args[6][1].float() / float(self.model.infer_action_scheduler.num_train_timesteps)
        dh, da = action_projection(world1 - world0, gate, self.ow, self.hw, sigma)
        history = dict(k=kw, v=vw, mask=mask) if use_current_as_history else self.history
        valid = history is not None and history['k'].shape == kw.shape and torch.equal(history['mask'], mask)
        if valid:
            previous_read = read(q1, k1, v1, history['k'], history['v'])
            th, ta = action_projection(now.float() - previous_read.float(), gate, self.ow, self.hw, sigma)
        else:
            th, ta = torch.zeros_like(dh), torch.zeros_like(da)
        clean = cached_clean(self.model, state, args)
        clean0 = state[8][4]
        convergence = clean[:, :8] - clean0[:, :8]
        revision = torch.zeros_like(convergence)
        if valid and not use_current_as_history:
            revision = clean[:, :8] - history['action'][:, 8:16]
        result = dict(temporal_action=action_summary(ta), denoise_action=action_summary(da),
                      temporal_hidden=hidden_summary(th, residual), denoise_hidden=hidden_summary(dh, residual),
                      cached_convergence=action_summary(convergence), plan_revision=action_summary(revision),
                      temporal_action_tokens=ta[0], denoise_action_tokens=da[0],
                      cached_clean8=clean[0, :8], history_valid=valid)
        return result
