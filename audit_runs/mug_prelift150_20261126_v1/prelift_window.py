"""Frozen three-plan intervention dispatched through the parent's stage-budget arm."""


class Window:
    router_arm = "stage_budget"

    def __init__(self, numbers):
        self.numbers = numbers
        self.high = 0

    def decide(self, snapshot, index):
        use_high = index + 1 in self.numbers
        self.high += int(use_high)
        return dict(arm=self.router_arm, intervention="prelift150", plan_index=index,
                    budget=150 if use_high else 97, phase="frozen_baseline_window",
                    triggered=use_high, state_known=True, upgrade_count=self.high,
                    privileged_state_used=False,
                    decision_input="frozen_scene_window_and_current_plan_number")
