"""One scheduled upgrade at an independent scene's first eligible plan."""


class PositionController:
    def __init__(self, scheduled_index0):
        if scheduled_index0 is not None and (type(scheduled_index0) is not int or scheduled_index0 < 1):
            raise ValueError(('Expected a donor index past the first plan, or None', scheduled_index0))
        self.arm = 'yoked_once'
        self.scheduled_index0 = scheduled_index0
        self.reset()

    def reset(self):
        self.next_plan_index = 0
        self.trigger_plan_index = None

    def decide(self, plan_index):
        if type(plan_index) is not int or plan_index != self.next_plan_index:
            raise ValueError(('Expected one sequential plan decision', plan_index, self.next_plan_index))
        triggered = self.scheduled_index0 == plan_index
        if triggered:
            self.trigger_plan_index = plan_index
        self.next_plan_index += 1
        return dict(rules_version='same_task_yoked_20261124_v1', arm=self.arm,
                    plan_index=plan_index, budget=165 if triggered else 97,
                    triggered=triggered, upgrade_count=int(self.trigger_plan_index is not None),
                    scheduled_index0=self.scheduled_index0, trigger_plan_index=self.trigger_plan_index,
                    decision_input='plan_index_only', rule='donor_time_reached' if triggered else 'budget97')
