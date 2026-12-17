"""Select a budget from current observations and the previous planned action chunk."""
from functools import lru_cache
import numpy as np
from common import ROOT, protocol, read
from phase_features import input_vector, predict, rgb_features


@lru_cache(None)
def models():
    return read(ROOT/'SELECTORS.json')['models']


class LearnedController:
    def __init__(self, arm):
        self.arm = arm
        self.with_rgb = arm=='rgb_action_budget'
        self.heads = models()[arm]
        self.reset()

    def reset(self):
        self.previous = None
        self.pending = None
        self.index = 0
        self.high_plans = 0

    def decide(self, index, proprio, image=None):
        assert index==self.index and self.pending is None
        p = np.asarray(proprio).reshape(14)
        assert np.isfinite(p).all()
        rgb = rgb_features(image) if self.with_rgb else None
        budget, reason, scores = 97, 'first_plan_fixed97', {}
        if self.previous is not None:
            old, last_p, last_rgb = self.previous
            row = input_vector(old,p,last_p,rgb,last_rgb)
            scores = {name:predict(head,row) for name,head in self.heads.items()}
            high = scores['approach_or_contact']>=self.heads['approach_or_contact']['threshold']
            low = scores['transport_proxy']>=self.heads['transport_proxy']['threshold']
            if high:
                if self.high_plans < protocol()['max_high_plans']:
                    budget, reason = 150, 'predicted_approach_or_contact'
                else:
                    reason = 'high_budget_cap'
            elif low:
                budget, reason = 70, 'predicted_transport'
            else:
                reason = 'ambiguous'
        self.high_plans += int(budget==150)
        self.pending = p,rgb
        return dict(arm=self.arm,plan_index=index,budget=budget,phase=reason,rule=reason,
                    triggered=budget==150,upgrade_count=self.high_plans,state_known=True,scores=scores,
                    decision_input='previous_action_and_current_proprio_rgb' if self.with_rgb else
                                   'previous_action_and_current_proprio',
                    privileged_state_used=False)

    def remember(self, action):
        assert self.pending is not None
        chunk=np.asarray(action).reshape(32,14)
        assert np.isfinite(chunk).all()
        self.previous = (chunk,*self.pending)
        self.pending = None
        self.index += 1
