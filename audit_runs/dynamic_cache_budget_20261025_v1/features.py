"""Features available before choosing a budget-specific action suffix.

The diagnostic probe executes the mandatory first step and three layers of the
second step, then stops. No later activations or completed actions are read.
"""
import numpy as np
import torch
from runtime import ActionLoop


class ProbeDone(Exception):
    pass


class Probe:
    def __init__(self, model):
        self.entries = {}
        self.loop = ActionLoop(model, observer=self.observe)

    def observe(self, step, layer, before, after, residual, skip):
        if step < 2 and layer < 3:
            self.entries[step,layer] = (after.detach().float().clone(), residual.detach().float().clone())
        if step==1 and layer==2:
            raise ProbeDone()

    def run(self, *args):
        self.entries = {}
        self.loop(*args)
        raise AssertionError('Probe should stop in second step')

    def values(self):
        assert len(self.entries)==6
        result = {}
        for layer in range(3):
            for ix, kind in enumerate(('hidden','residual')):
                a,b = self.entries[0,layer][ix],self.entries[1,layer][ix]
                rel = (b-a).abs().mean()/a.abs().mean().clamp_min(1e-8)
                cos = torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0)
                result[f'probe_l{layer}_{kind}_rel_l1'] = float(rel)
                result[f'probe_l{layer}_{kind}_cos_distance'] = float(1-cos)
                result[f'probe_l{layer}_{kind}_rms'] = float(a.square().mean().sqrt())
        result['probe_score'] = sum(result[f'probe_l{l}_hidden_rel_l1'] for l in range(3))/3
        return result


class WorldTap:
    def __init__(self, fn):
        self.fn = fn
        self.current = None

    def __call__(self, **kwargs):
        result = self.fn(**kwargs)
        values = []
        for layer in (0,9,19,29):
            x = result[1][layer].float()
            x = x.reshape(-1,x.shape[-1])
            for v in (x.mean(0),x.std(0,unbiased=False)):
                values.append(torch.nn.functional.adaptive_avg_pool1d(v[None,None],8).flatten())
        self.current = torch.cat(values).cpu().numpy().copy()
        return result


def observation_features(image, proprio, world, previous=None):
    """History contains observations only, and is reset at episode boundaries."""
    image = torch.nn.functional.adaptive_avg_pool2d(image.float(),(12,10)).cpu().numpy().ravel()
    proprio = proprio.float().cpu().numpy().ravel()
    world = np.asarray(world, dtype=np.float64)
    current = (image.copy(),proprio.copy(),world.copy())
    result = {f'obs_proprio_{i}':float(v) for i,v in enumerate(proprio)}
    result.update({f'world_{i:02d}':float(v) for i,v in enumerate(world)})
    result['obs_history_available'] = float(previous is not None)
    previous = current if previous is None else previous
    for name, new, old in zip(('image','proprio','world'),current,previous):
        delta = new-old
        result[f'obs_{name}_l1'] = float(np.mean(np.abs(delta)))
        result[f'obs_{name}_rms'] = float(np.sqrt(np.mean(delta**2)))
        result[f'obs_{name}_rel_l1'] = float(np.mean(np.abs(delta))/max(np.mean(np.abs(old)),1e-8))
    # Both are explicitly testable heuristics, not asserted risk measures.
    result['obs_score'] = result['obs_image_l1']+result['obs_proprio_l1']
    result['world_score'] = result['obs_world_rel_l1']
    assert all(np.isfinite(v) for v in result.values())
    return result,current
