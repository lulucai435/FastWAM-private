"""Consume one causal decision, then run one existing compiled ACS graph."""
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
        self.case = case
        self.plan_index = 0
        self.high_plans = 0
        self.last = None
        self.pending_decision = None

    def prepare_decision(self, plan_index, decision):
        assert not self.warming
        assert self.case is not None
        assert self.pending_decision is None, 'Previous decision has not been consumed'
        assert type(plan_index) is int and plan_index == self.plan_index, 'Decision does not belong to the next plan'
        budget = decision['budget']
        assert type(budget) is int and budget in (97, 165)
        assert plan_index > 0 or budget == 97, 'All first plans must use 97'
        assert budget != 165 or self.high_plans == 0, 'Only one upgrade is allowed'
        arm = self.case['arm']
        assert arm in ('fixed97', 'acquire_once', 'yoked_once')
        assert decision['arm'] == arm and decision['plan_index'] == plan_index
        assert decision['triggered'] is (budget == 165)
        if arm == 'fixed97':
            assert budget == 97
        elif arm == 'yoked_once':
            assert budget == (165 if plan_index == self.case['scheduled_index0'] else 97), 'Fixed position schedule changed'
            assert decision['decision_input'] == 'plan_index_only'
        elif budget == 165:
            assert decision['state_known'] is True, 'Unknown stages must retain budget97'
            assert decision['eligible']['acquire_once'] is True
        assert decision['upgrade_count'] == self.high_plans + int(budget == 165)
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
            # Warmup neither consumes the queued decision nor changes episode state.
            return self.warm(args)
        queued = self.pending_decision
        assert queued is not None, 'A scored plan needs a current-state decision'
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
