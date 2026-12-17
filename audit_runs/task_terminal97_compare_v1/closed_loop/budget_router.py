"""Exactly one existing whole-loop ACS graph per fixed-budget scored plan."""
import copy
import os
import torch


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
        from common import masks
        from runtime import ActionLoop, GraphLoop
        self.model = model
        self.bank = masks(os.environ["SR_TASK"])
        graphs = {}
        self.loops = {}
        for arm, spec in self.bank.items():
            digest = spec['mask_sha256']
            if digest not in graphs:
                graphs[digest] = GraphLoop(ActionLoop(model, mask=spec['mask'], compiled=True))
            self.loops[arm] = graphs[digest]
        assert set(self.loops) == {'fixed97','shared_new','task97'}
        self.warming = False
        self.reset(None)

    def reset(self, case):
        self.case = case
        self.plan_index = 0
        self.high_plans = 0
        self.last = None
        self.pending_decision = None

    def prepare_decision(self, plan_index, decision):
        from budget_controller import BUDGETS
        assert not self.warming and self.case is not None
        assert self.pending_decision is None, 'Previous decision has not been consumed'
        assert type(plan_index) is int and plan_index == self.plan_index
        arm = self.case['arm']
        assert arm in BUDGETS and decision['arm'] == arm
        assert type(decision['budget']) is int and decision['budget'] == BUDGETS[arm], 'Fixed budget changed'
        assert type(decision['plan_index']) is int and decision['plan_index'] == plan_index
        assert decision['decision_input'] == 'predeclared_arm_only'
        assert decision['diagnostic_state_used_for_decision'] is False
        self.pending_decision = dict(plan_index=plan_index, decision=copy.deepcopy(decision))

    def freeze(self):
        for graph in self.loops.values():
            graph.allow_capture = False

    def warm(self, args):
        from runtime import ActionLoop
        metrics, outputs = {}, {}
        for arm in self.loops:
            counter = CallCounter(self.bank[arm]['mask'])
            eager = ActionLoop(self.model, mask=self.bank[arm]['mask'], observer=counter)(*args).clone()
            assert counter.visits == 300 and counter.calls == 97
            value = self.loops[arm](*args).clone()
            delta = value.float() - eager.float()
            rmse = float(delta.square().mean().sqrt())
            peak = float(delta.abs().max())
            assert rmse <= .02 and peak <= .25
            assert torch.equal(value, self.loops[arm](*args)), 'Graph replay changed action'
            outputs[arm] = value
            metrics[arm] = dict(actual_layer_calls=counter.calls, max_abs=peak, rmse=rmse)
        for arm in ('fixed97','shared_new','task97','fixed97'):
            assert torch.equal(outputs[arm], self.loops[arm](*args))
        self.gate = dict(passed=True, budgets=metrics, replay_exact=True, switch_isolation_exact=True)
        return outputs['fixed97']

    def __call__(self, *args):
        if self.warming:
            # Warmup never consumes a scored decision or advances its index.
            return self.warm(args)
        queued = self.pending_decision
        assert queued is not None, 'A scored plan needs its fixed-budget decision'
        assert queued['plan_index'] == self.plan_index
        budget = queued['decision']['budget']
        arm = queued['decision']['arm']
        action = self.loops[arm](*args)
        self.last = dict(budget=budget, layer_calls=budget,
                         mask_sha256=self.bank[arm]['mask_sha256'],
                         shadow_extra_layer_calls=0, plan_index=self.plan_index,
                         decision=queued['decision'], high_plans_before=self.high_plans)
        self.high_plans += int(budget == 165)
        self.plan_index += 1
        self.pending_decision = None
        return action
