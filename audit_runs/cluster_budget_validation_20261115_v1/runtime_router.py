"""Per-plan 97/165 ACS selection after one shared native first step.

All arms use the same eager ActionLoop block implementation. The cluster arm
alone captures Q/K/V and reads its signal, and its measured inference time
therefore includes those costs. This pilot makes no graph-speed claim.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from gate_model import GateModel, build_history_features
from live_probe import FirstStepCapture, LiveProbe, VideoCapture
from runtime import ActionLoop

ROOT = Path(__file__).resolve().parent
CONTROLLERS = ('fixed97', 'fixed165', 'cold97', 'random', 'cluster')


class CallCounter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.visits = 0
        self.calls = 0
        self.mask = None

    def select(self, mask):
        self.mask = mask

    def __call__(self, step, layer, before, after, residual, skip):
        if (step, layer) != divmod(self.visits, 30):
            raise AssertionError('ACS block visit order changed')
        expected = False if self.mask is None else self.mask[step][layer]
        if bool(skip) != bool(expected):
            raise AssertionError('Observed ACS freshness differs from selected schedule')
        self.visits += 1
        self.calls += int(not skip)


class Router:
    def __init__(self, model, gate_path=None, schedules_path=None):
        self.model = model
        path = Path(schedules_path) if schedules_path else ROOT / 'SCHEDULES.json'
        arms = json.loads(path.read_text())['arms']
        self.bank = {int(arm['calls']): arm for arm in arms}
        if set(self.bank) != {97, 165}:
            raise ValueError('Expected the frozen terminal97/global50 schedule pair')
        for budget, arm in self.bank.items():
            if len(arm['mask']) != 10 or any(len(row) != 30 for row in arm['mask']):
                raise ValueError('Invalid ten-step thirty-layer ACS schedule')
            if any(arm['mask'][0]) or sum(not skip for row in arm['mask'] for skip in row) != budget:
                raise ValueError('Both ACS arms must share the initial thirty fresh blocks')
        self.counter = CallCounter()
        self.loops = {budget: ActionLoop(model, mask=arm['mask'], compiled=False, observer=self.counter)
                      for budget, arm in self.bank.items()}
        self.reference = {budget: ActionLoop(model, mask=arm['mask'], compiled=False)
                          for budget, arm in self.bank.items()}
        self.gate_model = GateModel(Path(gate_path) if gate_path else ROOT / 'TRAINED_GATE.npz')
        self.probe = LiveProbe(model)
        self.warming = False
        self.case = None
        self.plan_index = 0
        self.previous_bank = None
        self.current_bank = None
        self.last = None
        self.last_feature_vector = None
        self.last_features = None
        self.gate = None
        self.native_prefill = model.mot.prefill_video_cache_tensor

        def prefill(*args, **kwargs):
            observe = self.warming or (self.case is not None and self.case['controller'] == 'cluster')
            if not observe:
                self.current_bank = None
                return self.native_prefill(*args, **kwargs)
            with VideoCapture(model) as capture:
                result = self.native_prefill(*args, **kwargs)
            self.current_bank = capture.bank
            self.current_kv_exact = all(
                torch.equal(self.current_bank['k'][i], result[0][i]) and
                torch.equal(self.current_bank['v'][i], result[1][i]) for i in range(30))
            if not self.current_kv_exact:
                raise AssertionError('Observed video K/V differs from native prefill result')
            return result

        model.mot.prefill_video_cache_tensor = prefill

    def reset(self, case):
        if case['controller'] not in CONTROLLERS:
            raise ValueError(('Unknown controller', case['controller']))
        if int(case.get('first_budget', 165)) not in (97, 165):
            raise ValueError('Cold start must use a frozen ACS budget')
        self.case = dict(case)
        self.plan_index = 0
        self.previous_bank = self.current_bank = None
        self.last = None
        self.last_feature_vector = None
        self.last_features = None

    def freeze(self):
        # Interface compatibility with the rollout adapter; no lazy graphs exist.
        return None

    def _choose_without_history(self):
        controller = self.case['controller']
        if controller == 'fixed97': return 97, {'decision': 'fixed97'}
        if controller == 'fixed165': return 165, {'decision': 'fixed165'}
        if self.plan_index == 0:
            return int(self.case.get('first_budget', 165)), {'decision': 'configured_cold_start'}
        if controller == 'cold97': return 97, {'decision': 'cold_start_then97'}
        if controller == 'random':
            seed = int(self.case.get('random_seed', 20261115))
            material = f"{self.case['task']}|{self.case['scene_seed']}|{self.plan_index}|{seed}".encode()
            value = int.from_bytes(hashlib.sha256(material).digest()[:8], 'big') / 2**64
            probability = float(self.case['random_high_probability'])
            if not 0 <= probability <= 1:
                raise ValueError('Random upgrade probability outside [0,1]')
            return (165 if value < probability else 97), dict(decision='causal_hash_random',
                random_u=value, random_high_probability=probability, random_seed=seed)
        if controller != 'cluster' or self.previous_bank is None:
            raise RuntimeError('Later cluster decisions require the immediately preceding video bank')
        return None, {'decision': 'world_action_cluster'}

    def _first(self, args, capture):
        latents, context, context_mask, vk, vv, mask, ts, ds = args
        if latents.shape != (1, 32, 14) or ts.shape != (10,) or ds.shape != (10,):
            raise ValueError('Unexpected native inference geometry')
        timestep = ts[0].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
        if not bool((timestep.float() == self.model.infer_action_scheduler.num_train_timesteps).all()):
            raise ValueError('Expected first denoising step at sigma=1')
        loop = self.loops[97]
        loop.current_step = 0
        kwargs = dict(latents_action=latents, timestep_action=timestep, context=context,
            context_mask=context_mask, video_cache_k=vk, video_cache_v=vv,
            action_attention_mask=mask, cache=[None] * 30)
        observer = FirstStepCapture(self.model, vk, mask) if capture else None
        if observer is None:
            pred, cache = loop.steps[loop.mask[0]](**kwargs)
        else:
            with observer:
                pred, cache = loop.steps[loop.mask[0]](**kwargs)
        return self.model.infer_action_scheduler.step(pred, ds[0], latents), cache, observer

    def _suffix(self, args, latents, cache, budget):
        _, context, context_mask, vk, vv, mask, ts, ds = args
        loop = self.loops[budget]
        self.counter.select(loop.mask)
        for step in range(1, 10):
            loop.current_step = step
            timestep = ts[step].unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
            pred, cache = loop.steps[loop.mask[step]](latents_action=latents,
                timestep_action=timestep, context=context, context_mask=context_mask,
                video_cache_k=vk, video_cache_v=vv, action_attention_mask=mask, cache=cache)
            latents = self.model.infer_action_scheduler.step(pred, ds[step], latents)
        return latents

    def _run(self, args, force_budget=None, warm_history=False):
        if self.case is None:
            raise RuntimeError('Reset the router with an episode case before inference')
        budget, decision = self._choose_without_history()
        use_feature = self.case['controller'] == 'cluster' and self.plan_index > 0
        use_feature = use_feature or warm_history
        if force_budget is not None:
            if force_budget not in (97,165): raise ValueError('Invalid forced warmup budget')
            budget = force_budget
        if use_feature and self.current_bank is None:
            raise RuntimeError('Normal video prefill was not observed; do not install PrefillGraph')
        self.counter.reset()
        torch.cuda.synchronize(); started = time.perf_counter()
        latents, cache, action_capture = self._first(args, capture=use_feature)
        torch.cuda.synchronize(); prefix_ms = (time.perf_counter() - started) * 1000
        if self.counter.visits != 30 or self.counter.calls != 30:
            raise AssertionError('Shared prefix must execute exactly thirty fresh blocks')
        signal_ms = 0.
        feature_vector = None
        gate_result = None
        if use_feature:
            before_calls = (self.counter.visits, self.counter.calls)
            previous = self.current_bank if warm_history else self.previous_bank
            torch.cuda.synchronize(); started = time.perf_counter()
            video_features, action_features = self.probe.read(self.current_bank, previous, action_capture)
            feature_vector = build_history_features(video_features, action_features)
            gate_result = self.gate_model.predict(feature_vector)
            torch.cuda.synchronize(); signal_ms = (time.perf_counter() - started) * 1000
            if (self.counter.visits, self.counter.calls) != before_calls:
                raise AssertionError('Signal readout executed extra ACS blocks')
            if force_budget is None:
                budget = gate_result['budget']
                decision.update({key: value for key, value in gate_result.items() if key != 'budget'})
            del video_features, action_features, action_capture
        if budget not in (97,165): raise AssertionError('No budget was selected')
        torch.cuda.synchronize(); started = time.perf_counter()
        action = self._suffix(args, latents, cache, budget)
        torch.cuda.synchronize(); suffix_ms = (time.perf_counter() - started) * 1000
        if self.counter.visits != 300 or self.counter.calls != budget:
            raise AssertionError(('Actual ACS block count mismatch', self.counter.visits, self.counter.calls, budget))
        record = dict(**decision, budget=budget, layer_calls=self.counter.calls,
            actual_layer_visits=self.counter.visits, shared_prefix_calls=30,
            continuation_calls=budget-30, mask_sha256=self.bank[budget]['mask_sha256'],
            shadow_extra_layer_calls=0, signal_extra_layer_calls=0, plan_index=self.plan_index,
            history_available=self.previous_bank is not None,
            history_valid=self.previous_bank is not None, prefix_calls=30, suffix_calls=budget-30,
            signal_evaluated=use_feature, controller=self.case['controller'],
            prefix_ms=prefix_ms, signal_ms=signal_ms, suffix_ms=suffix_ms,
            totalfeature_ms=signal_ms, gate_score=None if gate_result is None else gate_result['score'],
            backend='eager_shared_first30_then_selected_ACS_suffix',
            video_capture=self.case['controller']=='cluster')
        if force_budget is not None:
            record.update(decision='forced_warmup', forced_budget=force_budget,
                          warm_gate_result=gate_result)
        return action, record, feature_vector

    @torch.no_grad()
    def warm(self, args):
        if self.current_bank is None:
            raise RuntimeError('Warmup must observe one eager video prefill')
        outputs, metrics = {}, {}
        previous_before = self.previous_bank
        index_before = self.plan_index
        for budget in (97,165):
            reference = self.reference[budget](*args).clone()
            actual, record, feature = self._run(args, force_budget=budget, warm_history=True)
            if not torch.equal(reference, actual):
                error = actual.float()-reference.float()
                raise AssertionError(('Split ACS warmup differs from original eager loop', budget,
                                      float(error.square().mean().sqrt()), float(error.abs().max())))
            if feature.shape != (681,) or not np.isfinite(feature).all():
                raise AssertionError('Warm readout has invalid gate features')
            outputs[budget] = actual.clone()
            metrics[str(budget)] = dict(actual_layer_calls=record['layer_calls'],
                shared_prefix_calls=30, continuation_calls=budget-30, exact_native_eager=True,
                signal_extra_layer_calls=0, signal_ms=record['signal_ms'])
        # One repeated low path checks that a prior high path left no action cache.
        repeated, record, _ = self._run(args, force_budget=97, warm_history=True)
        if not torch.equal(outputs[97], repeated):
            raise AssertionError('High-to-low switch retained action cache state')
        if self.previous_bank is not previous_before or self.plan_index != index_before:
            raise AssertionError('Warmup committed live episode history')
        self.gate = dict(passed=True, budgets=metrics, replay_exact=True,
                         switch_isolation_exact=True, feature_dimensions=681,
                         backend='eager', cold_start_budget=self.case.get('first_budget',165))
        return outputs[97]

    @torch.no_grad()
    def __call__(self, *args):
        if self.warming:
            return self.warm(args)
        action, record, feature = self._run(args)
        self.last = record
        self.last_feature_vector = feature
        self.last_features = feature
        if self.case['controller'] == 'cluster':
            if self.current_bank is None:
                raise AssertionError('Cluster plan must retain current world for next plan')
            self.previous_bank = self.current_bank
        self.current_bank = None
        self.plan_index += 1
        return action
