"""Exactly one existing whole-loop ACS graph per window-budget scored plan."""
import copy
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
        self.bank = masks()
        self.loops = {b: GraphLoop(ActionLoop(model, mask=a['mask'], compiled=True))
                      for b, a in self.bank.items()}
        assert set(self.loops) == {97, 165}
        self.warming = False
        self.reset(None)

    def reset(self, case):
        self.case = copy.deepcopy(case)
        self.plan_index = 0
        self.high_plans = 0
        self.last = None
        self.pending_decision = None

    def prepare_decision(self, plan_index, decision):
        from common import budget_for
        assert not self.warming and self.case is not None
        assert self.pending_decision is None, 'Previous decision has not been consumed'
        assert type(plan_index) is int and plan_index == self.plan_index
        assert self.case['kind'] == 'window' and self.case['arm'] == 'window165'
        assert decision['arm'] == self.case['arm']
        assert type(decision['budget']) is int and decision['budget'] == budget_for(self.case, plan_index), \
            'Budget differs from the frozen window'
        assert type(decision['plan_index']) is int and decision['plan_index'] == plan_index
        assert type(decision['window_start0']) is int and decision['window_start0'] == self.case['start']
        assert type(decision['window_width']) is int and decision['window_width'] == self.case['width']
        assert decision['decision_input'] == 'predeclared_window_and_plan_index_only'
        assert decision['diagnostic_state_used_for_decision'] is False
        self.pending_decision = dict(plan_index=plan_index, decision=copy.deepcopy(decision))

    def freeze(self):
        for graph in self.loops.values():
            graph.allow_capture = False

    def warm(self, args):
        from runtime import ActionLoop
        metrics, outputs = {}, {}
        for budget in (97, 165):
            counter = CallCounter(self.bank[budget]['mask'])
            eager = ActionLoop(self.model, mask=self.bank[budget]['mask'], observer=counter)(*args).clone()
            assert counter.visits == 300 and counter.calls == budget
            value = self.loops[budget](*args).clone()
            delta = value.float() - eager.float()
            rmse = float(delta.square().mean().sqrt())
            peak = float(delta.abs().max())
            assert rmse <= .02 and peak <= .25
            assert torch.equal(value, self.loops[budget](*args)), 'Graph replay changed action'
            outputs[budget] = value
            metrics[str(budget)] = dict(actual_layer_calls=counter.calls, max_abs=peak, rmse=rmse)
        for budget in (97, 165, 97):
            assert torch.equal(outputs[budget], self.loops[budget](*args))
        self.gate = dict(passed=True, budgets=metrics, replay_exact=True, switch_isolation_exact=True)
        return outputs[97]

    def __call__(self, *args):
        if self.warming:
            # Warmup never consumes a scored decision or advances its index.
            return self.warm(args)
        queued = self.pending_decision
        assert queued is not None, 'A scored plan needs its predeclared window decision'
        assert queued['plan_index'] == self.plan_index
        budget = queued['decision']['budget']
        action = self.loops[budget](*args)
        self.last = dict(budget=budget, layer_calls=budget,
                         mask_sha256=self.bank[budget]['mask_sha256'],
                         shadow_extra_layer_calls=0, plan_index=self.plan_index,
                         decision=queued['decision'], high_plans_before=self.high_plans)
        self.high_plans += int(budget == 165)
        self.plan_index += 1
        self.pending_decision = None
        return action
