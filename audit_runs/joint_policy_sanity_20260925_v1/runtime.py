"""Python-boundary instrumentation; never hooks inside compiled graphs."""
import functools
import hashlib
import json

import numpy as np
import torch


def tensor_hash(value):
    value = value.detach().cpu().contiguous()
    h = hashlib.sha256(str((str(value.dtype), list(value.shape))).encode())
    h.update(value.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Environment:
    def __init__(self, env):
        self.env, self.current, self.steps = env, None, 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        if self.current is not None:
            i = len(self.current['executed_actions'])
            if i >= 16 or not np.array_equal(np.asarray(action, dtype=np.float32),
                                            np.asarray(self.current['execution_action'][i], dtype=np.float32)):
                raise ValueError('Executed action is not the E16 generated prefix')
        result = self.env.step(action)
        if self.current is not None:
            self.current['executed_actions'].append(np.asarray(action).tolist())
            self.steps += 1
        return result


class Adapter:
    def __init__(self, evaluator, model, method):
        self.evaluator, self.model, self.method = evaluator, model, method
        self.original_infer, self.original_predict = model.infer_action, evaluator._predict_action_chunk
        self.noise = torch.randn((1, 48, 2, 14, 28), generator=torch.Generator().manual_seed(71))
        self.plans, self.environment = [], None

    def install(self):
        from audit_one_pass_future_kv import trace_calls

        @functools.wraps(self.original_infer)
        def infer(*args, **kwargs):
            import torch._inductor.config as config
            if args or config.emulate_precision_casts:
                raise ValueError('Unexpected inference or modified precision settings')
            from torch._dynamo.utils import counters
            before = int(counters['stats'].get('unique_graphs', 0))
            first_inputs = {}
            if not self.plans:
                first_inputs = dict(observation_sha256=tensor_hash(kwargs['input_image']),
                                    proprio_sha256=tensor_hash(kwargs['proprio']))
            with trace_calls(self.model, True) as (trace, prepared):
                result = self.original_infer(**dict(kwargs, return_sampling_metadata=True,
                    future_video_noise=self.noise if self.method == 'joint' else None))
            expected_tokens = 294 if self.method == 'joint' else 98
            if len(trace['prefill']) != 1 or trace['prefill'][0]['tokens'] != expected_tokens:
                raise ValueError('Wrong prefill count or shape')
            if len(trace['action']) != 10:
                raise ValueError('Wrong Action NFE')
            for call in trace['action']:
                if call['key_shapes'] != [[1, 98, 3072]]*30 or call['value_shapes'] != [[1, 98, 3072]]*30:
                    raise ValueError('Action consumed non-current KV')
                if call['mask_shape'] != [32, 130]:
                    raise ValueError('Wrong action mask')
            prefill = trace['prefill'][0]
            if prefill['current_tokens'] != 98 or not prefill['current_cannot_see_future'] or not prefill['future_can_see_all']:
                raise ValueError('Invalid causal video mask')
            sampling = result['sampling']
            expected_noise = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
            if sampling['actual_nfe'] != 10 or not torch.equal(sampling['initial_noise'], expected_noise):
                raise ValueError('Action seed or sampler changed')
            if not self.plans:
                first_inputs.update(action_noise_sha256=tensor_hash(sampling['initial_noise']),
                    conditioning_sha256=hashlib.sha256(json.dumps(dict(prompt=kwargs['prompt'],
                        video_context=tensor_hash(prepared[0]['video_context'])), sort_keys=True).encode()).hexdigest())
            self.last = dict(plan_index=len(self.plans), **first_inputs,
                normalized_action=result['action'].tolist(),
                prefill_token_counts=[expected_tokens], action_cache_token_counts=[98]*10,
                action_mask_shapes=[c['mask_shape'] for c in trace['action']],
                current_cannot_see_future=prefill['current_cannot_see_future'],
                emulate_precision_casts=bool(config.emulate_precision_casts),
                compile_graphs_delta=int(counters['stats'].get('unique_graphs', 0))-before,
                future_noise_seed=71 if self.method == 'joint' else None,
                sampling={k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                          for k, v in sampling.items()}, executed_actions=[])
            # Do not retain large future-KV exports between planning calls.
            result.pop('future_video_cache', None)
            return result

        @functools.wraps(self.original_predict)
        def predict(*args, **kwargs):
            if self.plans and len(self.plans[-1]['executed_actions']) != 16:
                raise ValueError('Replanning interval changed')
            self.last = None
            result = self.original_predict(*args, **kwargs)
            if self.last is None:
                raise ValueError('Missing policy invocation')
            self.last['execution_action'] = np.asarray(result[0], dtype=np.float32).tolist()
            self.plans.append(self.last)
            self.environment.current = self.last
            return result

        self.model.infer_action, self.evaluator._predict_action_chunk = infer, predict

    def restore(self):
        self.model.infer_action, self.evaluator._predict_action_chunk = self.original_infer, self.original_predict
