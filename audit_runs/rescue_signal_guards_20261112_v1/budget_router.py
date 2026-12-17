"""Two existing whole-loop ACS graphs; one selected graph per scored plan."""
import torch
from common import masks, budget_for
from runtime import ActionLoop, GraphLoop


class CallCounter:
    def __init__(self, mask): self.mask = mask; self.visits = self.calls = 0

    def __call__(self, step, layer, before, after, residual, skip):
        assert (step, layer) == divmod(self.visits, 30)
        assert bool(skip) == self.mask[step][layer]
        self.visits += 1; self.calls += int(not skip)


class Router:
    def __init__(self, model):
        self.model = model; self.bank = masks()
        self.loops = {b: GraphLoop(ActionLoop(model, mask=a['mask'], compiled=True)) for b, a in self.bank.items()}
        self.warming = False; self.case = None; self.plan_index = 0; self.last = None

    def reset(self, case): self.case = case; self.plan_index = 0

    def freeze(self):
        for g in self.loops.values(): g.allow_capture = False

    def warm(self, args):
        metrics = {}; outputs = {}
        for b in (97, 165):
            counter = CallCounter(self.bank[b]['mask'])
            eager = ActionLoop(self.model, mask=self.bank[b]['mask'], observer=counter)(*args).clone()
            assert counter.visits == 300 and counter.calls == b
            value = self.loops[b](*args).clone(); delta = value.float() - eager.float()
            rmse = float(delta.square().mean().sqrt()); peak = float(delta.abs().max())
            assert rmse <= .02 and peak <= .25
            assert torch.equal(value, self.loops[b](*args)), 'Graph replay changed action'
            outputs[b] = value
            metrics[str(b)] = dict(actual_layer_calls=counter.calls, max_abs=peak, rmse=rmse)
        # Switching budgets must neither retain a previous plan cache nor alter either output.
        for b in (97, 165, 97): assert torch.equal(outputs[b], self.loops[b](*args))
        self.gate = dict(passed=True, budgets=metrics, replay_exact=True, switch_isolation_exact=True)
        return outputs[97]

    def __call__(self, *args):
        if self.warming: return self.warm(args)
        b = budget_for(self.case, self.plan_index)
        action = self.loops[b](*args)
        self.last = dict(budget=b, layer_calls=b, mask_sha256=self.bank[b]['mask_sha256'],
                         shadow_extra_layer_calls=0, plan_index=self.plan_index)
        self.plan_index += 1
        return action
