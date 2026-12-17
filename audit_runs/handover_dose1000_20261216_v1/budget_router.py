"""Every scored plan executes one frozen mask. The numeric gate uses eager same-mask actions."""
import os
import torch

from common import bank, check_decision
from runtime_no_coverage import ActionLoop, GraphLoop


class CallCounter:
    def __init__(self, mask):
        self.mask = mask
        self.visits = self.calls = 0

    def __call__(self, step, layer, before, after, residual, skip):
        assert (step, layer) == divmod(self.visits, 30)
        assert bool(skip) == self.mask[step][layer]
        self.visits += 1
        self.calls += int(not skip)


class Router:
    def __init__(self, model):
        self.model = model
        self.arm = os.environ['SR_ARM']
        self.bank = bank(os.environ['SR_TASK'], self.arm)
        self.graphs = {b: GraphLoop(ActionLoop(model, mask=None if b == 300 else record["mask"], compiled=True))
                       for b, record in self.bank.items()}
        self.counters = {b: CallCounter(record['mask']) for b, record in self.bank.items()}
        self.eager = {b: ActionLoop(model, mask=record['mask'], observer=self.counters[b])
                      for b, record in self.bank.items()}
        self.full_eager = ActionLoop(model)
        self.warming = False
        self.reset()

    def reset(self):
        self.index = self.high_count = 0
        for graph in self.graphs.values():
            graph.allow_capture = True
        self.pending = None
        self.last = None
        self.backend = None

    def same_mask_eager(self, budget, args):
        counter = self.counters[budget]
        counter.visits = counter.calls = 0
        result = self.eager[budget](*args)
        assert (counter.visits,counter.calls) == (300,budget)
        return self.full_eager(*args) if budget == 300 else result

    def prepare(self, decision):
        assert self.pending is None
        check_decision(self.arm, self.index, decision, self.high_count)
        self.pending = decision

    def warm(self, args):
        assert self.index == 0 and self.backend is None
        metrics, outputs, eager_outputs = {}, {}, {}
        for budget, record in self.bank.items():
            graph = self.graphs[budget]
            eager = self.same_mask_eager(budget,args).clone()
            output = graph(*args).clone()
            assert torch.isfinite(eager).all() and torch.isfinite(output).all()
            delta = output.float() - eager.float()
            rmse, peak = float(delta.square().mean().sqrt()), float(delta.abs().max())
            assert torch.equal(output, graph(*args))
            eager_outputs[budget] = eager
            outputs[budget] = output
            metrics[str(budget)] = dict(actual_layer_calls=budget, rmse=rmse, max_abs=peak,
                                         compiled_gate_passed=rmse <= .02 and peak <= .25,
                                         mask_sha256=record['mask_sha256'])
        for budget in reversed(self.graphs):
            assert torch.equal(outputs[budget], self.graphs[budget](*args))
        for graph in self.graphs.values():
            graph.allow_capture = False
        graph_pass = all(m['compiled_gate_passed'] for m in metrics.values())
        self.backend = 'compiled_graph' if graph_pass else 'same_mask_eager'
        if not graph_pass:
            for budget in reversed(self.eager):
                assert torch.equal(eager_outputs[budget],self.same_mask_eager(budget,args))
        self.gate = dict(passed=True,compiled_gate_passed=graph_pass,backend=self.backend,
                         numerical_fallback=not graph_pass,rmse_limit=.02,peak_limit=.25,
                         budgets=metrics,switch_isolation_exact=True,replay_exact=True)
        return (outputs if graph_pass else eager_outputs)[self.pending['budget']]

    def __call__(self, *args):
        assert self.pending is not None
        if self.warming:
            return self.warm(args)
        budget = self.pending['budget']
        assert self.backend in ('compiled_graph','same_mask_eager')
        result = ((self.full_eager(*args) if budget == 300 else self.same_mask_eager(budget,args)) if self.backend == 'same_mask_eager'
                  else self.graphs[budget](*args))
        self.last = dict(decision=self.pending, planning_index=self.index, budget=budget,backend=self.backend,
                         mask_sha256=self.bank[budget]['mask_sha256'],
                         layer_calls=self.gate['budgets'][str(budget)]['actual_layer_calls'],
                         shadow_extra_layer_calls=0)
        self.index += 1
        self.high_count += int(budget == 150)
        self.pending = None
        return result
