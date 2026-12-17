"""Four fixed closed-loop N1 interventions; no teacher/probe/adaptive calls.

Only the episode's first plan is N10. Priors live in normalized action space.
This module selects inputs and verifies returned sampler metadata; it does not
change the model, its scheduler, preprocessing, or action execution transform.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

from adaptive_refinement_audit import build_zero_filled_action_prior


METHOD_SPECS = {
    'zero_prior_n1_s075': (.75, False),
    'previous_prior_n1_s075': (.75, True),
    'zero_prior_n1_s050': (.50, False),
    'previous_prior_n1_s050': (.50, True),
}
METHODS = tuple(METHOD_SPECS)
HORIZON, EXECUTION, ACTION_DIM, SEED, SHIFT = 32, 10, 7, 42, 5.0


@dataclass(frozen=True)
class PlanInputs:
    index: int
    nfe: int
    start_sigma: float
    prior: torch.Tensor | None

    @property
    def bootstrap(self):
        return self.index == 0

    def overrides(self):
        return dict(num_inference_steps=self.nfe, start_sigma=self.start_sigma,
                    action_prior=self.prior, return_sampling_metadata=True,
                    return_video_probe_cache=False)


class N1Policy:
    """Owns the previous GENERATED chunk; no external teacher slot exists."""
    def __init__(self, method: str):
        if method not in METHODS:
            raise ValueError(f'Unknown fixed method: {method}')
        self.method = method
        self.reset()

    def reset(self):
        self.index = 0
        self.previous = None
        self.pending = None

    def begin_plan(self, executed_since_previous: int) -> PlanInputs:
        if self.pending is not None:
            raise ValueError('Previous plan has not been accepted')
        if executed_since_previous != (0 if self.index == 0 else EXECUTION):
            raise ValueError('Replanning must occur after exactly ten executed actions')
        prior = None
        sigma, nfe = (1.0, 10) if self.index == 0 else (METHOD_SPECS[self.method][0], 1)
        if self.index > 0:
            if not METHOD_SPECS[self.method][1]:
                prior = torch.zeros((HORIZON, ACTION_DIM), dtype=torch.float32)
            else:
                if self.previous is None:
                    raise ValueError('Missing own previously generated chunk')
                prior, overlap = build_zero_filled_action_prior(self.previous, EXECUTION, HORIZON)
                assert overlap == 22
                assert torch.equal(prior[:22], self.previous[10:32])
                assert torch.count_nonzero(prior[22:]).item() == 0
        self.pending = PlanInputs(self.index, nfe, sigma, prior)
        return self.pending

    def accept(self, result: dict, scheduler, *, schedule_dtype: torch.dtype) -> dict:
        plan = self.pending
        if plan is None:
            raise ValueError('No pending plan')
        action = result['action'].detach().to(device='cpu', dtype=torch.float32)
        if tuple(action.shape) != (HORIZON, ACTION_DIM) or not torch.isfinite(action).all():
            raise ValueError('Invalid generated action chunk')
        sampling = result['sampling']
        if (sampling['requested_nfe'], sampling['actual_nfe'], sampling['start_sigma']) != (
                plan.nfe, plan.nfe, plan.start_sigma):
            raise ValueError('Fixed NFE/sigma contract violated')
        # This exactly matches released infer_action's CPU-local seeded RNG.
        # Shape includes batch dimension, then strips it just as metadata does.
        expected_noise = torch.randn((1, HORIZON, ACTION_DIM), dtype=torch.float32,
                                     generator=torch.Generator(device='cpu').manual_seed(SEED))[0]
        noise = sampling['initial_noise'].detach().float().cpu()
        if not torch.equal(noise, expected_noise):
            raise ValueError('Released action-noise convention changed')
        expected_flow = noise if plan.prior is None else (
            (1 - plan.start_sigma) * plan.prior + plan.start_sigma * noise)
        if not torch.equal(sampling['initial_flow_state'].detach().float().cpu(), expected_flow):
            raise ValueError('Initial flow state does not match the fixed prior equation')
        expected_t, expected_d = scheduler.build_inference_schedule(
            plan.nfe, torch.device('cpu'), schedule_dtype, shift_override=SHIFT,
            start_sigma=plan.start_sigma)
        for key, expected in (('timesteps', expected_t), ('deltas', expected_d)):
            if not torch.equal(sampling[key].detach().float().cpu(), expected.float()):
                raise ValueError('Not the independently constructed proper-N schedule')
        ideal_t, ideal_d = scheduler.build_inference_schedule(
            plan.nfe, torch.device('cpu'), torch.float32, shift_override=SHIFT,
            start_sigma=plan.start_sigma)
        if not (abs(ideal_t[0].item() / 1000 - plan.start_sigma) < 1e-6
                and abs(plan.start_sigma + ideal_d.sum().item()) < 1e-6
                and torch.all(ideal_d < 0)):
            raise ValueError('Schedule does not span the full requested flow interval')
        record = dict(index=plan.index, bootstrap=plan.bootstrap, nfe=plan.nfe,
                      start_sigma=plan.start_sigma, prior_source=(
                          'own_previous_chunk' if METHOD_SPECS[self.method][1] and not plan.bootstrap
                          else 'zero' if not METHOD_SPECS[self.method][1] and not plan.bootstrap else 'none'),
                      prior=None if plan.prior is None else plan.prior.tolist(),
                      normalized_action=action.tolist(),
                      initial_noise=noise.tolist(), initial_flow_state=expected_flow.tolist(),
                      timesteps=sampling['timesteps'].detach().float().cpu().tolist(),
                      deltas=sampling['deltas'].detach().float().cpu().tolist(),
                      ideal_sigma_nodes=[*(ideal_t / 1000).tolist(), 0.0],
                      schedule_dtype=str(schedule_dtype),
                      ideal_clean_endpoint=0.0,
                      quantized_delta_sum_endpoint=plan.start_sigma + expected_d.float().sum().item())
        # Own a copy: later graph reuse or external mutation cannot change it.
        self.previous = action.clone()
        self.index += 1
        self.pending = None
        return record
