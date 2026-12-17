"""A frozen contiguous high-budget window; physics is never a policy input."""
import copy


class WindowBudgetController:
    def __init__(self, spec):
        if not isinstance(spec, dict) or spec.get('kind') != 'window' or spec.get('arm') != 'window165':
            raise ValueError(('Unsupported window specification', spec))
        if type(spec.get('start')) is not int or spec['start'] < 0:
            raise ValueError(('Invalid zero-based window start', spec.get('start')))
        if type(spec.get('width')) is not int or spec['width'] not in (1, 2, 4):
            raise ValueError(('Invalid window width', spec.get('width')))
        self.spec = copy.deepcopy(spec)
        self.reset()

    def reset(self):
        self.plan_index = 0

    def decide(self, plan_index):
        """Accept only a sequential index and consult the frozen window."""
        from common import budget_for
        if type(plan_index) is not int or plan_index != self.plan_index:
            raise ValueError(('Nonsequential plan index', plan_index, self.plan_index))
        decision = dict(arm=self.spec['arm'], plan_index=plan_index,
                        budget=budget_for(self.spec, plan_index),
                        window_start0=self.spec['start'], window_width=self.spec['width'],
                        decision_input='predeclared_window_and_plan_index_only',
                        diagnostic_state_used_for_decision=False)
        self.plan_index += 1
        return decision
