"""Use the 165-block graph exactly on the first scored plan of each rollout."""

class FirstPlanController:
    def reset(self):
        self.next_index = 0

    def decide(self, plan_index):
        if plan_index != self.next_index:
            raise ValueError(f'Expected plan {self.next_index}, received {plan_index}')
        self.next_index += 1
        return dict(arm='plan1_once', decision_input='plan_index_only', plan_index=plan_index,
                    budget=165 if plan_index == 0 else 97, triggered=(plan_index == 0),
                    upgrade_count=1, scheduled_index0=0)
