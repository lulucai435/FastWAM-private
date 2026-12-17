"""One causal33 prefix, lightweight readout, frozen decision, one ACS suffix."""
import hashlib
import time
from contextlib import contextmanager
import numpy as np
import torch
from common import masks, bundle
from decision import decide
from legacy_runtime import GraphLoop
from validation_runtime import ValidationSegments, probe_v2, feature_source


@contextmanager
def count_fresh(model):
    original = model.mot._build_expert_attention_io
    layers = {id(b): i for i, b in enumerate(model.action_expert.blocks)}; seen = []
    def wrapped(*args, **kwargs):
        seen.append(layers[id(kwargs['block'])]); return original(*args, **kwargs)
    model.mot._build_expert_attention_io = wrapped
    try: yield seen
    finally: model.mot._build_expert_attention_io = original


def base_readout(payload):
    h0, r0, h1, r1, clean0 = payload
    return torch.cat((probe_v2._base.metric_tensor(h0, r0, h1, r1), feature_source.coarse_motion(clean0))).float()


def action_summary(action):
    a = action.float()[0, :8]
    # Python-list advanced indexing builds a CPU index and copies it to CUDA,
    # which is illegal during eager CUDA Graph capture. Views + concat stay on
    # the device and preserve the original channel order and reduction shape.
    arms = torch.cat((a[:, :6], a[:, 7:13]), dim=1)
    grippers = torch.stack((a[:, 6], a[:, 13]), dim=1)
    return torch.stack((a.square().mean().sqrt(), a.square().mean(-1).sqrt().max(),
                        grippers.abs().max(), arms.square().mean(-1).sqrt().max()))


def make_revision_readout(model):
    def run(x, cache_tail, latents, timestep, previous):
        # CUDA Graph captures eager BF16 additions, preserving discovery math.
        # No fresh transformer layer is evaluated here.
        for residual in cache_tail: x = x + residual
        sigma = timestep.float() / float(model.infer_action_scheduler.num_train_timesteps)
        clean = latents.float() - sigma * model.action_expert.post(x).float()
        return action_summary(clean[:, :8] - previous[:, 8:16])
    return run


class Router:
    def __init__(self, model, method):
        self.model, self.method = model, method; self.bank = masks(); self.fit = bundle()
        self.segments = ValidationSegments(model, compiled=True)
        self.prefix = GraphLoop(self.segments.main_prefix)
        self.control = GraphLoop(self.segments.compile(base_readout))
        self.revision_fn = make_revision_readout(model)
        self.revision = GraphLoop(self.revision_fn)
        self.suffix_fn = {b: self.segments.suffix(self.bank[b]['mask']) for b in (97, 138, 165)}
        self.suffix = {b: GraphLoop(fn) for b, fn in self.suffix_fn.items()}
        self.warming = False; self.proprio = None; self.prompt = None
        self.last = None; self.gate = None; self.force_budget = None
        self.reset_episode('uninitialized', -1, -1)

    def reset_episode(self, task, index, seed):
        self.previous = None; self.previous_digest = None; self.previous_prompt = None; self.plan_index = 0
        digest = hashlib.sha256(f'revision_budget_v1:{task}:{index}:{seed}'.encode()).digest()
        self.rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))

    def features(self, state, args, previous, include_revision):
        controls = self.control(state[8])
        parts = [controls]
        if include_revision:
            parts.append(self.revision(state[1], state[6][3:], state[0], args[6][1], previous))
        packed = torch.cat(parts).float().cpu().numpy().copy()
        return np.concatenate((np.asarray(self.proprio, dtype=float).reshape(14), packed))

    def warm(self, args, state):
        eager = ValidationSegments(self.model, compiled=False)
        with count_fresh(self.model) as pc: es = eager.main_prefix(*args)
        assert pc == list(range(30)) + [0, 1, 2]
        metrics = {}; counts = {}; before = {}
        for b in self.suffix:
            with count_fresh(self.model) as sc: ea = eager.suffix(self.bank[b]['mask'])(es[:7], *args[1:]).clone()
            assert pc + sc == [i for row in self.bank[b]['mask'] for i, skip in enumerate(row) if not skip]
            action = self.suffix[b](state[:7], *args[1:]).clone(); delta = action.float() - ea.float()
            m = dict(max_abs=float(delta.abs().max()), rmse32=float(delta.square().mean().sqrt()))
            assert m['max_abs'] <= .25 and m['rmse32'] <= .02, m
            assert torch.equal(action, self.suffix_fn[b](state[:7], *args[1:]))
            assert torch.equal(action, self.suffix[b](state[:7], *args[1:]))
            before[b] = action; metrics[str(b)] = m; counts[str(b)] = len(pc) + len(sc)
        previous = before[165].float().clone()
        with count_fresh(self.model) as readout_calls:
            f = self.features(state, args, previous, True)
        assert readout_calls == [] and np.isfinite(f).all() and len(f) == 45
        direct = self.revision_fn(state[1], state[6][3:], state[0], args[6][1], previous)
        captured = self.revision(state[1], state[6][3:], state[0], args[6][1], previous)
        assert torch.equal(direct, captured), 'Revision CUDA Graph changed eager readout'
        for b in before: assert torch.equal(before[b], self.suffix[b](state[:7], *args[1:]))
        self.gate = dict(passed=True, actual_prefix_calls=33, actual_total_calls=counts, backend_metrics=metrics,
            compiled_repeat_exact=True, readout_does_not_change_actions=True, readout_fresh_blocks=0,
            revision_graph_matches_eager=True, warmup_does_not_commit_history=True)
        return before[97]

    def freeze(self):
        for g in (self.prefix, self.control, self.revision, *self.suffix.values()): g.allow_capture = False

    def __call__(self, *args):
        state = self.prefix(*args)
        if self.warming: return self.warm(args, state)
        fixed = self.method.startswith('fixed')
        valid = self.plan_index > 0 and self.previous_prompt == self.prompt
        if self.method == 'revision': valid = valid and self.previous is not None
        features = None; score = threshold = draw = None; readout_ms = selector_ms = 0.
        reason = '' if valid else 'first_plan_or_prompt_change'
        history_digest = self.previous_digest if valid and self.method == 'revision' else None
        if fixed: budget = int(self.method[5:]); reason = 'fixed_policy'
        elif not valid: budget = 165
        elif self.method == 'random':
            started = time.perf_counter(); draw = float(self.rng.random())
            budget = 165 if draw < self.fit['random_high_probability'] else 97
            selector_ms = (time.perf_counter() - started) * 1000
        else:
            started = time.perf_counter()
            features = self.features(state, args, self.previous, self.method == 'revision')
            readout_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter(); fitted = self.fit['models'][self.method]; threshold = fitted['threshold']
            budget, score, reason = decide(fitted['model'], threshold, features, True)
            selector_ms = (time.perf_counter() - started) * 1000
        if self.force_budget is not None: budget = self.force_budget
        action = self.suffix[budget](state[:7], *args[1:])
        started = time.perf_counter()
        if self.method == 'revision': self.previous = action.detach().float().clone()
        self.previous_prompt = self.prompt
        self.last = dict(budget=budget, layer_calls=budget, prefix_calls=33, suffix_calls=budget - 33,
            mask_sha256=self.bank[budget]['mask_sha256'], history_valid=bool(valid), fallback_reason=reason,
            predicted_distance_log=score, threshold=threshold, random_draw=draw,
            feature_wall_ms=readout_ms, selector_cpu_ms=selector_ms,
            history_enqueue_ms=(time.perf_counter() - started) * 1000,
            history_action_sha256=history_digest, decision_override=self.force_budget,
            selector_features=features.tolist() if features is not None and np.isfinite(features).all() else None,
            shadow_extra_layer_calls=0)
        self.plan_index += 1
        return action
