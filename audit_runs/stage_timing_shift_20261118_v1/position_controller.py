"""State-independent comparator: upgrade only zero-based plan index three."""

RULES_VERSION = 'fixed_plan4_once_20261118_v1'


class PositionController:
    def __init__(self, arm='fixed_plan4_once'):
        if arm != 'fixed_plan4_once':
            raise ValueError(('Unsupported position-control arm', arm))
        self.arm = arm
        self.reset()

    def reset(self):
        self.next_plan_index = 0
        self.upgrade_count = 0
        self.trigger_plan_index = None

    def decide(self, plan_index):
        # There is deliberately no observation, state, task, outcome, or phase
        # argument. The same plan index always selects the same budget.
        if type(plan_index) is not int or plan_index != self.next_plan_index:
            raise ValueError(('Expected one sequential plan decision', plan_index, self.next_plan_index))
        triggered = plan_index == 3
        if triggered:
            assert self.upgrade_count == 0
            self.upgrade_count = 1
            self.trigger_plan_index = 3
        result = dict(rules_version=RULES_VERSION, arm=self.arm,
                      plan_index=plan_index, budget=165 if triggered else 97,
                      triggered=triggered, upgrade_count=self.upgrade_count,
                      trigger_plan_index=self.trigger_plan_index,
                      decision_input='plan_index_only',
                      rule='fixed_fourth_plan_upgrade' if triggered else 'all_other_plans97')
        self.next_plan_index += 1
        return result
