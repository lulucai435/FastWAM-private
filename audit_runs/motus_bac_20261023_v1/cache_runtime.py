"""Cache actual gated additive branches; preserve native fresh arithmetic exactly."""
import ast
import inspect
import textwrap
from types import MethodType
import numpy as np
import torch

KINDS = ('joint', 'cross', 'ffn')
METHODS = ('process_joint_attention', 'process_cross_attention', 'process_ffn')


def instrument_tree(source, kind):
    tree = ast.parse(textwrap.dedent(source))
    names = ('video_tokens', 'action_tokens', 'und_tokens') if kind == 'joint' else ('video_tokens',)
    hits = []
    class Capture(ast.NodeTransformer):
        def visit_BinOp(self, node):
            self.generic_visit(node)
            if isinstance(node.op, ast.Add) and isinstance(node.left, ast.Name) and node.left.id in names:
                idx = names.index(node.left.id)
                hits.append(idx)
                node.right = ast.Call(func=ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                    attr='_bac_capture', ctx=ast.Load()), args=[ast.Constant(kind),
                    ast.Name(id='layer_idx', ctx=ast.Load()), ast.Constant(idx), node.right], keywords=[])
            return node
    tree = Capture().visit(tree)
    assert sorted(hits) == list(range(len(names))), (kind, hits)
    return ast.fix_missing_locations(tree)


def instrument(fn, kind):
    tree = instrument_tree(inspect.getsource(fn), kind)
    ns = {}
    exec(compile(tree, inspect.getsourcefile(fn), 'exec'), fn.__globals__, ns)
    return ns[fn.__name__]


def action_only_inference(fn):
    """Remove only the terminal VAE decode block; retain final latents for diagnostics."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    body = tree.body[0].body
    hits = []
    for i, node in enumerate(body):
        if isinstance(node, ast.With) and any(isinstance(n, ast.Attribute) and n.attr == 'decode_video'
                                             for n in ast.walk(node)):
            hits.append(i)
    assert len(hits) == 1
    i = hits[0]
    body[i:i+1] = ast.parse('self._last_video_latent = video_latent\npredicted_frames = None').body
    tree = ast.fix_missing_locations(tree)
    ns = {}
    exec(compile(tree, inspect.getsourcefile(fn), 'exec'), fn.__globals__, ns)
    return ns[fn.__name__], ast.unparse(tree)


class Collector:
    def __init__(self):
        self.entries = {}

    def __call__(self, kind, layer, step, branch, value):
        key = (kind, layer, step, branch)
        assert key not in self.entries
        self.entries[key] = value.detach()

    def statistics(self):
        result = np.empty((30, 3, 10, 10), dtype=np.float64)
        branch_result = {}
        for l in range(30):
            for k, kind in enumerate(KINDS):
                sims = []
                for b in range(3 if kind == 'joint' else 1):
                    x = torch.stack([self.entries.pop((kind,l,t,b)) for t in range(10)]).float().flatten(1)
                    unit = torch.nn.functional.normalize(x, dim=1, eps=1e-8)
                    sim = (unit @ unit.T).cpu().numpy()
                    assert np.isfinite(sim).all()
                    sims.append(sim)
                # A shared invocation updates all three modalities together.
                # Equal modality weighting prevents video token count dominating ACS.
                result[l,k] = np.mean(sims, axis=0)
                if kind == 'joint': branch_result[l] = np.stack(sims)
        assert not self.entries
        return result, np.stack([branch_result[l] for l in range(30)])


class Cache:
    def __init__(self, module, mask=None, observer=None):
        self.module, self.observer = module, observer
        self.mask = np.zeros((10,30,3), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        assert self.mask.shape == (10,30,3) and not self.mask[0].any()
        self.original = [getattr(module, name) for name in METHODS]
        self.fresh = [MethodType(instrument(fn,kind),module) for fn,kind in zip(self.original,KINDS)]
        self.begin()

    def begin(self):
        self.cache = {}
        self.calls = np.zeros((30,3), dtype=int)
        self.skips = np.zeros(3, dtype=int)
        self.current = None

    def capture(self, kind, layer, branch, value):
        k = KINDS.index(kind)
        assert self.current == (kind, layer)
        step = self.calls[layer,k]-1
        self.cache.setdefault((layer,k), {})[branch] = value.detach()
        if self.observer is not None:
            self.observer(kind, layer, step, branch, value)
        return value

    def wrapper(self, k):
        def call(*args, **kwargs):
            assert not kwargs, 'Pinned native methods use positional calls'
            layer = args[4] if k == 0 else args[2]
            step = self.calls[layer,k]
            assert step < 10
            self.calls[layer,k] += 1
            if self.mask[step,layer,k]:
                assert self.observer is None
                old = self.cache[(layer,k)]
                inputs = (args[0], args[1], args[6]) if k == 0 else (args[0],)
                assert len(old) == len(inputs)
                assert all(x.shape == old[b].shape for b,x in enumerate(inputs))
                result = tuple(x + old[b] for b,x in enumerate(inputs))
                self.skips[k] += 1
                return result if k == 0 else result[0]
            self.current = (KINDS[k], layer)
            return self.fresh[k](*args)
        return call

    def __enter__(self):
        assert not hasattr(self.module, '_bac_capture')
        self.module._bac_capture = self.capture
        for k,name in enumerate(METHODS):setattr(self.module,name,self.wrapper(k))
        return self

    def verify(self):
        assert (self.calls == 10).all(), self.calls.tolist()
        assert np.array_equal(self.skips, self.mask.sum(axis=(0,1)))

    def __exit__(self, *exc):
        for name, fn in zip(METHODS,self.original):setattr(self.module,name,fn)
        del self.module._bac_capture
        self.cache.clear()
