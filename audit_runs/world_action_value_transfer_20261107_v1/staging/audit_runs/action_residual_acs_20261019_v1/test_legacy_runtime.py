"""CPU semantic tests; CUDA/data numerical checks live in benchmark.py."""
import sys
import types
import unittest
from unittest.mock import patch

import torch
from legacy_runtime import ActionLoop, adapt_infer, make_schedule, schedule_counts


class FakeExpert:
    blocks = tuple(range(30))
    @staticmethod
    def prepare(action_tokens, timestep, context, context_mask):
        return action_tokens, timestep, timestep, context, context_mask, None
    @staticmethod
    def post(x):
        return x


class FakeMoT:
    num_layers = 30
    num_heads = 1
    def __init__(self):
        self.executed = []
    def _build_expert_attention_io(self, expert, block, x, freqs, t_mod):
        self.executed.append(block)
        return x*.001, x*0, x*0, x, None, None, None, None, False
    @staticmethod
    def _apply_expert_post_block_tensor(block, residual_x, mixed_attn_out, **kwargs):
        return residual_x + mixed_attn_out + (block+1)*.0001


class FakeScheduler:
    @staticmethod
    def step(pred, delta, sample):
        return sample+pred*delta


class FakeModel:
    device = 'cpu'
    action_expert = FakeExpert()
    infer_action_scheduler = FakeScheduler()
    def __init__(self):
        self.mot = FakeMoT()
    def infer_action(self, x):
        num_inference_steps = 10
        latents_action = x
        context = context_mask = action_attention_mask = torch.ones_like(x)
        video_cache_k = video_cache_v = [x]*30
        infer_timesteps_action = torch.arange(10.)
        infer_deltas_action = torch.full((10,), -.1)
        schedule = zip(infer_timesteps_action, infer_deltas_action)
        actual_nfe = 0
        for step_t_action, step_delta_action in schedule:
            latents_action = latents_action+step_delta_action
            actual_nfe += 1
        return {'action': latents_action, 'nfe': actual_nfe}


class RuntimeTests(unittest.TestCase):
    def test_schedules(self):
        for fraction, skipped in [(0,0),(.25,68),(.5,135),(.75,203)]:
            mask = make_schedule(fraction)
            self.assertEqual(mask, make_schedule(fraction))
            self.assertFalse(any(mask[0]))
            self.assertEqual(sum(map(sum,mask)),skipped)
            self.assertEqual(len(mask),10)
            if fraction:
                self.assertTrue(all(0<sum(row)<30 for row in mask[1:]))
            for variant in ['bypass','cached']:
                count = schedule_counts(mask,variant)
                self.assertEqual(count['full_invocations'],300-skipped)
                self.assertEqual(count['cache_reads'], skipped if variant=='cached' else 0)
                self.assertEqual(count['cache_updates'],300-skipped if variant=='cached' else 0)

    def test_residual_math_reset_and_counts(self):
        module = types.ModuleType('fastwam.models.wan22.mot')
        module.flash_attention = lambda q, **kw: q
        with patch.dict(sys.modules, {'fastwam.models.wan22.mot':module}):
            for variant in ['bypass','cached']:
                for fraction in [.25,.5,.75]:
                    model = FakeModel(); loop = ActionLoop(model,variant,fraction)
                    vk = vv = [torch.zeros(1,1,2)]*30
                    def run(initial):
                        return loop(initial, initial, initial, vk,vv,initial,torch.arange(10.),torch.full((10,),-.1))
                    for initial in [torch.ones(1,1,2), torch.full((1,1,2),7.), torch.ones(1,1,2)]:
                        model.mot.executed.clear()
                        actual = run(initial)
                        state = initial.clone(); residuals = [None]*30
                        for row in loop.mask:
                            hidden = state
                            for layer, skip in enumerate(row):
                                if skip:
                                    if variant == 'cached':
                                        hidden = hidden + residuals[layer]
                                else:
                                    before = hidden
                                    hidden = hidden + hidden*.001 + (layer+1)*.0001
                                    if variant == 'cached':
                                        residuals[layer] = hidden-before
                            state = state+hidden*-.1
                        torch.testing.assert_close(actual,state,rtol=0,atol=0)
                        self.assertEqual(len(model.mot.executed),300-sum(map(sum,loop.mask)))

    def test_adapter_preserves_other_model_work(self):
        model = FakeModel()
        def runner(latents, context, cm, vk,vv, mask, ts, ds):
            for delta in ds:
                latents = latents + delta
            return latents
        adapted = adapt_infer(model,runner)
        x = torch.ones(1,1,2)
        actual = adapted(x); expected = model.infer_action(x)
        self.assertEqual(actual['nfe'],10)
        torch.testing.assert_close(actual['action'],expected['action'],rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
