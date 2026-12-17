"""Causal phase rules for checking multiple ACS budgets in a simulator pilot."""
from .stage_controller import StageController, _distance


class PhaseController:
    VERSION = 'sim_phase_budget_smoke_v1'

    def __init__(self, arm):
        if arm not in ('fixed97', 'stage_budget'):
            raise ValueError(arm)
        self.arm = arm
        self.proxy = StageController('fixed97')
        self.reset()

    def reset(self):
        self.proxy.reset()
        self.upgrades = 0
        self.low_plans = 0
        self.first_upgrade = None

    def decide(self, snapshot, index):
        prior = self.proxy.previous
        row = self.proxy.decide(snapshot, index)
        budget, phase = 97, 'unknown_or_first'
        if prior is not None and row['state_known']:
            roles = set(snapshot['object_contact_roles'])
            previous_roles = set(prior['object_contact_roles'])
            hands = {'left_gripper', 'right_gripper'}
            held = roles & hands
            object_position = snapshot['object']['pose']['p']
            target_position = snapshot['target']['pose']['p']
            near_target = _distance(object_position, target_position) < .15
            distances = [m['tcp_object_distance_m'] for m in row['metrics']['sides'].values()]
            untracked_contact = any(not p['roles'] for p in snapshot['object_contact_partners'])
            if row['eligible']['acquire_once']:
                budget, phase = 150, 'acquisition_approach'
            elif held != (previous_roles & hands) or len(held) == 2:
                budget, phase = 150, 'gripper_contact_transition'
            elif held and near_target:
                budget, phase = 150, 'near_placement_target'
            elif not untracked_contact and (row['eligible']['transport_once'] or
                    ('table' in roles and not held and min(distances) >= .30)):
                budget, phase = 70, 'stable_move'
            else:
                phase = 'ambiguous'
        requested = budget
        if self.arm == 'fixed97' or (budget == 150 and self.upgrades >= 3):
            budget = 97
        if budget == 150:
            self.upgrades += 1
            if self.first_upgrade is None:
                self.first_upgrade = index
        self.low_plans += int(budget == 70)
        row.update(arm=self.arm, budget=budget, requested_budget=requested, phase=phase,
                   triggered=budget == 150, upgrade_count=self.upgrades,
                   upgrade_used=bool(self.upgrades), trigger_plan_index=self.first_upgrade,
                   rules_version=self.VERSION, rule=phase,
                   decision_input='current_and_past_simulator_state')
        return row
