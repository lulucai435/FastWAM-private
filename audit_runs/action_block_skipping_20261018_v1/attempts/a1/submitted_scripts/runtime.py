"""Opt-in audit runtime. No production source or weights are modified."""
import ast
import inspect
import textwrap
import time
import types
from fractions import Fraction

import torch


def make_schedule(fraction, layers=30, steps=10):
    """Error-diffused quotas per step, coprime layer permutation, rotated each step."""
    f = Fraction(str(fraction))
    if not 0 <= f <= 1:
        raise ValueError(fraction)
    masks = [[False] * layers]
    stride = 7
    import math
    while math.gcd(stride, layers) != 1:
        stride += 1
    for step in range(1, steps):
        count = int(f * layers * step + Fraction(1, 2)) - int(f * layers * (step-1) + Fraction(1, 2))
        selected = {(stride*j + 11*(step-1)) % layers for j in range(count)}
        masks.append([layer in selected for layer in range(layers)])
    return tuple(tuple(row) for row in masks)


def schedule_counts(mask, variant):
    total = sum(map(len, mask)); skipped = sum(sum(row) for row in mask)
    eligible = total-len(mask[0])
    return dict(eligible_skip_fraction=skipped/eligible, actual_skip_fraction=skipped/total,
                skipped_invocations=skipped, total_invocations=total, full_invocations=total-skipped,
                cache_reads=skipped if variant == 'cached' else 0,
                cache_updates=total-skipped if variant == 'cached' else 0)


def adapt_infer(model, runner):
    """Reuse original model call verbatim except its 10-step action loop.

    Keep scheduler construction and all upstream preparation in their original places.
    AST assertions fail closed if the upstream implementation changes.
    """
    original = model.infer_action
    fn = inspect.unwrap(original.__func__)
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    node = tree.body[0]
    node.decorator_list = []
    loops = [i for i, item in enumerate(node.body)
             if isinstance(item, ast.For) and isinstance(item.iter, ast.Name) and item.iter.id == 'schedule']
    assert len(loops) == 1
    replacement = ast.parse('''
latents_action = self._audit_runner(latents_action, context, context_mask, video_cache_k, video_cache_v, action_attention_mask, infer_timesteps_action, infer_deltas_action)
actual_nfe = num_inference_steps
''').body
    i = loops[0]; node.body[i:i+1] = replacement
    ast.fix_missing_locations(tree)
    namespace = dict(fn.__globals__)
    exec(compile(tree, '<audit-infer-action>', 'exec'), namespace)
    model._audit_runner = runner
    return types.MethodType(torch.inference_mode()(namespace[node.name]), model)


class ActionLoop:
    """One chunk's cache is a local variable; never persisted across model calls."""
    def __init__(self, model, variant='full', fraction=0., compiled=False):
        self.model, self.variant = model, variant
        self.mask = make_schedule(fraction, model.mot.num_layers, 10)
        self.compiled = compiled
        self.steps = {}
        self.compile_options = {'triton.cudagraphs': False}
        if variant == 'full':
            fn = model._denoise_action_with_video_cache
            self.full_step = (torch.compile(fn, fullgraph=True, dynamic=False,
                              options=self.compile_options) if compiled else fn)
        else:
            for row in set(self.mask):
                fn = self.make_step(row)
                self.steps[row] = (torch.compile(fn, fullgraph=True, dynamic=False,
                                  options=self.compile_options) if compiled else fn)

    def make_step(self, row):
        model, variant = self.model, self.variant
        mot, expert = model.mot, model.action_expert
        from fastwam.models.wan22.mot import flash_attention

        def step(latents_action, timestep_action, context, context_mask,
                 video_cache_k, video_cache_v, action_attention_mask, cache):
            x, _t, t_mod, ctx, ctx_mask, freqs = expert.prepare(
                action_tokens=latents_action, timestep=timestep_action,
                context=context, context_mask=context_mask)
            updated = []
            for layer, skip in enumerate(row):
                if skip:
                    if variant == 'cached':
                        x = x + cache[layer]
                    updated.append(cache[layer])
                    continue
                before = x
                block = expert.blocks[layer]
                q, k, v, residual, gate, shift, scale, mlp_gate, _ = mot._build_expert_attention_io(
                    expert=expert, block=block, x=x, freqs=freqs, t_mod=t_mod)
                mixed = flash_attention(q=q, k=torch.cat([video_cache_k[layer], k], dim=1),
                    v=torch.cat([video_cache_v[layer], v], dim=1), num_heads=mot.num_heads,
                    ctx_mask=action_attention_mask.to(device=q.device))
                x = mot._apply_expert_post_block_tensor(block=block, residual_x=residual,
                    mixed_attn_out=mixed, gate_msa=gate, shift_mlp=shift, scale_mlp=scale,
                    gate_mlp=mlp_gate, context=ctx, context_mask=ctx_mask)
                updated.append(x-before if variant == 'cached' else None)
            return expert.post(x), updated
        return step

    def __call__(self, latents, context, context_mask, vk, vv, mask, ts, ds):
        cache = [None] * self.model.mot.num_layers
        for step, (t, delta) in enumerate(zip(ts, ds)):
            timestep = t.unsqueeze(0).to(dtype=latents.dtype, device=self.model.device)
            kwargs = dict(latents_action=latents, timestep_action=timestep, context=context,
                          context_mask=context_mask, video_cache_k=vk, video_cache_v=vv,
                          action_attention_mask=mask)
            if self.variant == 'full':
                pred = self.full_step(**kwargs)
            else:
                pred, cache = self.steps[self.mask[step]](**kwargs, cache=cache)
            latents = self.model.infer_action_scheduler.step(pred, delta, latents)
        return latents


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)
    else:
        raise TypeError(type(value))


def clone_tree(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    return type(value)(clone_tree(x) for x in value)


def signature(args):
    return tuple((tuple(x.shape), x.dtype, x.device, tuple(x.stride())) for x in tensors(args))


class GraphLoop:
    """Capture the whole action loop. Copy EVERY live tensor input before replay."""
    def __init__(self, loop):
        self.loop = loop
        self.entries = {}
        self.capture_seconds = 0.
        self.capture_count = 0
        self.allow_capture = True

    def __call__(self, *args):
        key = signature(args)
        if key not in self.entries:
            if not self.allow_capture:
                raise RuntimeError('New CUDA Graph signature during steady-state timing')
            started = time.perf_counter()
            static = clone_tree(args)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.loop(*static)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self.loop(*static)
            torch.cuda.synchronize()
            self.entries[key] = (static, graph, result)
            self.capture_count += 1
            self.capture_seconds += time.perf_counter()-started
        static, graph, result = self.entries[key]
        for dst, src in zip(tensors(static), tensors(args)):
            dst.copy_(src)
        graph.replay()
        return result


class TimedLoop:
    """Events enabled only in the separate coarse pass, never normal wall timing."""
    def __init__(self, loop):
        self.loop, self.enabled = loop, False
        self.begin = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
    def __call__(self, *args):
        if self.enabled:
            self.begin.record()
        value = self.loop(*args)
        if self.enabled:
            self.end.record()
        return value
    def elapsed_ms(self):
        return self.begin.elapsed_time(self.end)
