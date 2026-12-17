"""Native residual observer preserved from the original 16-task calibration."""
import importlib.util
from pathlib import Path

import numpy as np

FRONTIER = Path(__file__).resolve().parent.parent/'corrected_budget_frontier_20261108_v1/run_experiment.py'


def load_runtime():
    spec = importlib.util.spec_from_file_location('frontier_runtime',FRONTIER)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    runtime.import_runtime()
    return runtime


class ResidualCosine:
    def __init__(self, torch):
        self.torch = torch
        self.reset()

    def reset(self):
        self.residuals = [[] for _ in range(30)]
        self.count = 0

    def __call__(self,t,l,before,after,residual,skip):
        assert not skip and (t,l)==divmod(self.count,30)
        self.count += 1
        self.residuals[l].append(residual.detach().float().flatten())

    def finish(self):
        assert self.count==300
        torch = self.torch
        x = torch.stack([torch.stack(layer) for layer in self.residuals])
        norms = torch.linalg.vector_norm(x,dim=-1)
        x = x/norms.clamp_min(1e-8).unsqueeze(-1)
        sims = x@x.transpose(1,2)
        low = norms<1e-8
        sims = sims.masked_fill(low.unsqueeze(-1)|low.unsqueeze(1),0.)
        sims = sims.masked_fill(low.unsqueeze(-1)&low.unsqueeze(1),1.)
        result = sims.clamp(-1,1).cpu().numpy()
        self.reset()
        assert result.shape==(30,10,10) and np.isfinite(result).all()
        return result
