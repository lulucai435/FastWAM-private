"""Predeclared static budgets; physical diagnostics are never policy inputs."""

BUDGETS = {'fixed97': 97, 'shared_new': 97, 'task97': 97}


class StaticBudgetController:
    def __init__(self, arm):
        if arm not in BUDGETS:
            raise ValueError(('Unsupported fixed-budget arm', arm))
        self.arm = arm
        self.reset()

    def reset(self):
        self.plan_index = 0

    def decide(self, plan_index):
        """Accept only a sequential plan index, never an observer snapshot."""
        if type(plan_index) is not int or plan_index != self.plan_index:
            raise ValueError(('Nonsequential plan index', plan_index, self.plan_index))
        decision = dict(arm=self.arm, plan_index=plan_index, budget=BUDGETS[self.arm],
                        decision_input='predeclared_arm_only',
                        diagnostic_state_used_for_decision=False)
        self.plan_index += 1
        return decision
