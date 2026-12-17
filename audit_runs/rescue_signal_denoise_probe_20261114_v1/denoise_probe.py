"""Fixed-noise full-denoiser consistency of two early ACS action candidates.

This is an expensive mechanism probe, not an online budget selector. It uses
two native first-fork branch blocks and eight all-fresh 30-block evaluations.
The primary target is the actual FM training target, noise minus candidate.
An after-input-cast target is saved solely to diagnose BF16 rounding effects.
"""
from __future__ import annotations

import torch

from branch_probe import BranchProbe


SIGMA = 0.5
NOISE_SEED = 20261114


class DenoiseProbe:
    """Return saved tensors for an independent float64 CPU loss calculation.

``previous_args`` must be captured by re-prefilling the previous *image* with
the current plan's proprio, prompt and other conditioning. Its current context
and mask are checked here; its full K/V bank replaces only the image condition.
All candidate generation uses the current image. No completed action suffix,
previous action, future observation or outcome label is consumed.
    """

    def __init__(self, model, schedules=None):
        self.model = model
        self.branch = BranchProbe(model, schedules=schedules)
        if int(model.mot.num_layers) != 30:
            raise ValueError('Expected exactly 30 action blocks')
        self.metadata = {
            'schema': 'fixed_noise_denoising_consistency_v1',
            'budget_order': [97, 165],
            'world_order': ['current', 'previous_image_current_context'],
            'noise_order': ['positive', 'negative'],
            'scopes': ['first8', 'first2'],
            'sigma': SIGMA, 'fixed_noise_seed': NOISE_SEED,
            'noise_generation': 'one CPU float32 randn seed; exact antithetic negative; shared across candidates and image conditions',
            'common_prefix_fresh_blocks': 33,
            'native_branch_step_zero_based': 2,
            'native_branch_fresh_layers': {'97': 7, '165': 29},
            'candidate_horizon': 32, 'action_dimensions': 14,
            'candidate_definition': 'native third-step input.float minus native sigma2 times native prediction.float, full horizon; no completed suffix',
            'evaluator': 'native model._denoise_action_with_video_cache, every one of 30 blocks fresh; current context and proprio held fixed; only full image K/V bank changes',
            'evaluation_timestep': SIGMA * float(model.infer_action_scheduler.num_train_timesteps),
            'num_train_timesteps': int(model.infer_action_scheduler.num_train_timesteps),
            'noised_definition': 'FP32 (1-sigma)*candidate+sigma*noise, then cast once to native action dtype',
            'target_semantics': {
                'primary': 'intended_target = noise.float - candidate.float, matching scheduler.training_target; CPU losses accumulate in float64',
                'diagnostic_only': 'effective_target = (actual_noised.float - candidate.float)/sigma; measures sensitivity to native-input rounding, not an alternate candidate',
            },
            'score_definition': '(L97_current-L165_current)-(L97_previous_image-L165_previous_image)',
            'current_gain_definition': 'L97_current-L165_current',
            'loss_definition': 'MSE over all 14 action coordinates of first8 or first2 tokens, mean over fixed positive/negative noise; report each noise separately',
            'training_weight': 'omitted: same fixed-timestep positive multiplicative constant for all cells',
            'actual_extra_postblock_calls': 242,
            'extra_native_branch_postblocks': 2,
            'extra_full_evaluator_postblocks': 240,
            'full_evaluator_calls': 8,
            'full_budget_suffixes': 0, 'labels_used': False,
            'cost_scope': '242 action fresh blocks after common33; excludes previous-image prefill, native preparations and reductions; exceeds saved budget and is not deployable directly',
            'limitations': [
                'Early candidates are noisy model estimates, not completed actions or ground-truth clean data.',
                'A low self-denoising loss is not a calibrated reward, likelihood or probability of task success.',
                'The evaluator is the same frozen model that generated candidates, so consistency can reflect self-preference.',
                'One antithetic noise pair and one fixed sigma are a short diagnostic, not an unbiased full-noise estimate.',
                'The two schedules are nonnested; the early candidate treatment includes layer allocation.',
                'Native BF16 rounding may be comparable to candidate differences; intended/effective targets and retained input differences are both saved.',
                'Previous image is a past observation with current proprio/prompt; the pairing is an intervention, not a past real state.',
            ],
        }

    def _check_worlds(self, args, previous_args):
        if len(args) != 8 or len(previous_args) != 8:
            raise ValueError('Expected two eight-element captured argument tuples')
        # Reusing an old plan's context would change proprio/text as well as image.
        for index in (1, 2, 5):
            if not torch.equal(args[index], previous_args[index]):
                raise ValueError(f'Current and previous-image contexts/masks differ at args[{index}]')
        for index in (3, 4):
            if len(args[index]) != 30 or len(previous_args[index]) != 30:
                raise ValueError('Expected full 30-layer visual K/V banks')
            for current, previous in zip(args[index], previous_args[index]):
                if current.shape != previous.shape or current.device != previous.device or current.dtype != previous.dtype:
                    raise ValueError('World banks must have equal native shapes, device and dtype')

    @torch.no_grad()
    def __call__(self, state, args, previous_args):
        if len(state) != 9 or len(state[6]) != 30:
            raise ValueError('Expected common33 state with all thirty residual caches')
        self._check_worlds(args, previous_args)
        scheduler = self.model.infer_action_scheduler
        x = state[1]
        for residual in state[6][3:]:
            x = x + residual
        shared_prediction = self.model.action_expert.post(x)
        third_input = scheduler.step(shared_prediction, args[7][1], state[0])
        if third_input.shape != (1, 32, 14):
            raise ValueError(f'Expected [1,32,14] action state, got {tuple(third_input.shape)}')
        prepared = self.branch._prepare(third_input, 2, args)
        sigma2 = args[6][2].float() / float(scheduler.num_train_timesteps)
        candidates = []
        for budget in (97, 165):
            pred, _, _ = self.branch._step(prepared, state[6], self.branch.bank[budget][2], args)
            candidates.append((third_input.float() - sigma2 * pred.float())[0].clone())
        candidates = torch.stack(candidates)

        generator = torch.Generator(device='cpu').manual_seed(NOISE_SEED)
        noise0 = torch.randn((32, 14), generator=generator, dtype=torch.float32, device='cpu')
        noise0 = noise0.to(device=third_input.device)
        noise = torch.stack((noise0, -noise0))
        noised_float = (1.0 - SIGMA) * candidates.unsqueeze(0) + SIGMA * noise.unsqueeze(1)
        noised_native = noised_float.to(dtype=third_input.dtype)
        noised_actual = noised_native.float()
        intended = noise.unsqueeze(1) - candidates.unsqueeze(0)
        effective = (noised_actual - candidates.unsqueeze(0)) / SIGMA

        history_args = list(args)
        history_args[3], history_args[4] = previous_args[3], previous_args[4]
        world_args = (args, tuple(history_args))
        timestep = torch.tensor([SIGMA * float(scheduler.num_train_timesteps)],
                                device=third_input.device, dtype=third_input.dtype)
        all_predictions = []
        for noise_index in range(2):
            budget_predictions = []
            for budget_index in range(2):
                # Use the exact native all-fresh evaluator for both worlds,
                # holding the input tensor, timestep and action context fixed.
                predictions = []
                for evaluation_args in world_args:
                    pred = self.model._denoise_action_with_video_cache(
                        latents_action=noised_native[noise_index, budget_index].unsqueeze(0),
                        timestep_action=timestep, context=args[1], context_mask=args[2],
                        video_cache_k=evaluation_args[3], video_cache_v=evaluation_args[4],
                        action_attention_mask=args[5])
                    predictions.append(pred[0].float().clone())
                budget_predictions.append(torch.stack(predictions))
            all_predictions.append(torch.stack(budget_predictions))
        predictions = torch.stack(all_predictions)
        pre_cast_delta = noised_float[:, 1] - noised_float[:, 0]
        native_delta = noised_actual[:, 1] - noised_actual[:, 0]
        before_rms = pre_cast_delta.square().mean((1, 2)).sqrt()
        after_rms = native_delta.square().mean((1, 2)).sqrt()
        if not bool((before_rms > 0).all()):
            raise RuntimeError('Both early candidates must differ before input casting')
        out = {
            'candidates': candidates.clone(),
            'noise': noise.clone(),
            'noised_before_cast': noised_float.clone(),
            'actual_noised': noised_actual.clone(),
            'intended_target': intended.clone(),
            'effective_target': effective.clone(),
            'predictions': predictions,
            'baseline_clean97_tokens': candidates[0:1, :8].clone(),
            'baseline_clean165_tokens': candidates[1:2, :8].clone(),
            'baseline_budget_delta_tokens': (candidates[1:2, :8] - candidates[0:1, :8]).clone(),
            'candidate_delta_rms': (candidates[1] - candidates[0]).square().mean().sqrt(),
            'candidate_rms_by_budget': candidates.square().mean((1, 2)).sqrt(),
            'budget_input_before_cast_delta_rms': before_rms,
            'budget_input_after_cast_delta_rms': after_rms,
            'budget_input_retained_ratio': after_rms / before_rms,
            'budget_input_difference_fraction': (noised_native[:, 1] != noised_native[:, 0]).float().mean((1, 2)),
            'quantization_rms': (noised_actual - noised_float).square().mean((2, 3)).sqrt(),
            'target_rounding_difference_rms': (effective - intended).square().mean((2, 3)).sqrt(),
        }
        metadata = dict(self.metadata, native_action_dtype=str(third_input.dtype),
                        current_context_matches_previous_image_context=True,
                        actual_fresh_calls_including_common33=275,
                        output_tensor_names=sorted(out))
        return {'features': out, 'metadata': metadata}
