"""Read the native low97 refresh correction at the 61-fresh decision point.

The feature compares the actual 22-fresh step6 output with an all-cached
counterfactual at the identical step6 input and sigma. The counterfactual adds
the thirty pre-step residuals and applies the action head: no fresh block.
Completed low/high actions are separate diagnostic methods, never features.
"""
from __future__ import annotations

import torch

from branch_probe import BranchProbe


class LateProbe:
    def __init__(self, model, schedules=None):
        self.model = model
        self.branch = BranchProbe(model, schedules=schedules)
        counts = {b: [sum(not skip for skip in row) for row in self.branch.bank[b]]
                  for b in (97, 165)}
        if counts[97] != [30, 3, 1, 1, 1, 3, 22, 5, 1, 30]:
            raise ValueError('The specified low97 native step counts changed')
        if sum(counts[165][2:]) != 132:
            raise ValueError('Expected 132 high-budget fresh blocks after common33')
        self.metadata = {
            'schema': 'native_late61_refresh_correction_v1',
            'budget': 97,
            'decision_step_zero_based': 6,
            'decision_total': 61,
            'common_prefix_fresh_blocks': 33,
            'actual_extra_postblock_calls': 28,
            'low_step_counts': counts[97],
            'fresh_layers': [i for i, skip in enumerate(self.branch.bank[97][6]) if not skip],
            'decision_step_fresh_blocks': 22,
            'counterfactual_fresh': 0,
            'counterfactual_definition': 'same step6 prepared input, then add all thirty ORIGINAL pre-step6 cached residuals and apply action head',
            'clean_definition': 'step6_input.float minus (timestep6.float/num_train_timesteps) times prediction.float',
            'correction_definition': 'clean_refreshed minus clean_cached; identical step6 input and sigma',
            'primary_scope': 'first8', 'secondary_scope': 'first2',
            'primary_score': 'RMS of correction over first8 action tokens and all14 action coordinates',
            'secondary_score': 'RMS of correction over first2 action tokens and all14 action coordinates',
            'native_scheduler_diagnostic': 'scheduler.step(refreshed_pred,delta6,input).float minus scheduler.step(cached_pred,delta6,input).float',
            'feature_full_suffixes': 0, 'feature_outcome_labels': False,
            'continue_low_fresh_blocks': 36,
            'restore_high_fresh_blocks_from_pristine_common33': 132,
            'online_low_total_fresh': 97,
            'online_high_total_fresh_after_computing_low61_then_restoring': 193,
            'restore_high_definition': 'restart at pristine common33, finish shared second-step cached tail, then run original high165 steps2..9',
            'limitations': [
                'The refresh correction measures actual native denoising change, not task reward or guaranteed benefit from raising budget.',
                'Fresh blocks combine current image, action and text/proprio computations; this is not an isolated causal visual-content effect.',
                'The low/high masks are nonnested; continuing high from low61 caches would define another algorithm and is not done here.',
                'RMS retains correction magnitude, not whether the direction improves an action.',
                'The final low/high actions are computed only via separate diagnostic APIs and must never enter predecision feature files.',
                'A high restore after low61 costs193 total fresh blocks, more than fixed165; actual allocation must account for this overhead.',
            ],
        }

    def _after_shared_second(self, state, args):
        if len(state) != 9 or len(state[6]) != 30 or len(args) != 8:
            raise ValueError('Expected pristine common33 nine-field state and eight captured arguments')
        if args[6].shape != (10,) or args[7].shape != (10,):
            raise ValueError('Expected ten denoising timesteps and deltas')
        x = state[1]
        for residual in state[6][3:]:
            x = x + residual
        prediction = self.model.action_expert.post(x)
        latents = self.model.infer_action_scheduler.step(prediction, args[7][1], state[0])
        return latents, state[6]

    @torch.no_grad()
    def __call__(self, state, args):
        latents, cache = self._after_shared_second(state, args)
        if latents.shape != (1, 32, 14):
            raise ValueError(f'Expected [1,32,14] latent, got {tuple(latents.shape)}')
        scheduler = self.model.infer_action_scheduler
        for step in range(2, 7):
            prepared = self.branch._prepare(latents, step, args)
            if step == 6:
                # Own the original residuals; the real refresh must not become
                # part of the all-cached counterfactual at this same input.
                input6 = latents.detach().clone()
                original_cache = tuple(residual.detach().clone() for residual in cache)
                x_cached = prepared[0]
                for residual in original_cache:
                    x_cached = x_cached + residual
                prediction_cached = self.model.action_expert.post(x_cached)
            prediction, cache, _ = self.branch._step(prepared, cache, self.branch.bank[97][step], args)
            latents = scheduler.step(prediction, args[7][step], latents)
        sigma = args[6][6].float() / float(scheduler.num_train_timesteps)
        clean_refreshed = input6.float() - sigma * prediction.float()
        clean_cached = input6.float() - sigma * prediction_cached.float()
        cached_latents = scheduler.step(prediction_cached, args[7][6], input6)
        features = {
            'clean_refreshed': clean_refreshed[0].clone(),
            'clean_cached': clean_cached[0].clone(),
            'correction_tokens': (clean_refreshed - clean_cached)[0].clone(),
            'step6_input': input6[0].float().clone(),
            'prediction_refreshed': prediction[0].float().clone(),
            'prediction_cached': prediction_cached[0].float().clone(),
            'latents_refreshed': latents[0].float().clone(),
            'latents_cached': cached_latents[0].float().clone(),
            'native_scheduler_step_delta': (latents.float() - cached_latents.float())[0].clone(),
            'sigma': sigma.clone(),
            'scheduler_delta': args[7][6].float().clone(),
        }
        owned_state = (latents.detach().clone(), tuple(residual.detach().clone() for residual in cache))
        metadata = dict(self.metadata, native_action_dtype=str(input6.dtype),
                        num_train_timesteps=int(scheduler.num_train_timesteps),
                        output_tensor_names=sorted(features))
        return {'features': features, 'low_state': owned_state, 'metadata': metadata}

    @torch.no_grad()
    def continue_low(self, low_state, args):
        """Diagnostic-only native low97 completion, steps7..9 (36 fresh)."""
        latents, cache = low_state
        if len(cache) != 30 or len(args) != 8:
            raise ValueError('Expected low61 native latent/cache and eight arguments')
        for step in range(7, 10):
            prepared = self.branch._prepare(latents, step, args)
            prediction, cache, _ = self.branch._step(prepared, cache, self.branch.bank[97][step], args)
            latents = self.model.infer_action_scheduler.step(prediction, args[7][step], latents)
        return latents.detach().clone()

    @torch.no_grad()
    def restore_high(self, state, args):
        """Diagnostic-only high165 completion from pristine common33 (132 fresh)."""
        latents, cache = self._after_shared_second(state, args)
        for step in range(2, 10):
            prepared = self.branch._prepare(latents, step, args)
            prediction, cache, _ = self.branch._step(prepared, cache, self.branch.bank[165][step], args)
            latents = self.model.infer_action_scheduler.step(prediction, args[7][step], latents)
        return latents.detach().clone()
