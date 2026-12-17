"""Causal, one-upgrade stage rules for a prospective privileged-state pilot."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math


RULES_VERSION = "stage_proxy_20261117_v1"


@dataclass(frozen=True)
class StageRules:
    near_object_m: float = 0.25
    approach_progress_m: float = 0.01
    lifted_above_initial_m: float = 0.02
    transport_progress_m: float = 0.005
    first_plan_budget: int = 97
    low_budget: int = 97
    high_budget: int = 165
    max_upgrades: int = 1


DEFAULT_RULES = StageRules()


def _distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _validate_state(state):
    """Explicit unavailable state is unknown; malformed valid state is a bug."""
    if state is None or state.get("valid") is False:
        return False
    if state["schema_version"] != 1:
        raise ValueError("Unsupported stage observation schema")
    if state["contact_observation"]["complete"] is not True:
        return False
    position = state["object"]["pose"]["p"]
    if len(position) != 3 or not all(math.isfinite(float(v)) for v in position):
        raise ValueError("Invalid object position")
    for side in ("left", "right"):
        tcp = state["robot"][side]["tcp_world_pose"]
        if len(tcp) != 7 or not all(math.isfinite(float(v)) for v in tcp):
            raise ValueError(("Invalid TCP pose", side))
    if not isinstance(state["object_contact_roles"], list):
        raise ValueError("Invalid object contact roles")
    return True


class StageController:
    ARMS = {"fixed97", "acquire_once", "transport_once"}

    def __init__(self, arm, rules=DEFAULT_RULES):
        aliases = {"baseline_97": "fixed97", "fixed_97": "fixed97"}
        self.arm = aliases.get(arm, arm)
        if self.arm not in self.ARMS:
            raise ValueError(("Unsupported stage-budget arm", arm))
        if not isinstance(rules, StageRules):
            raise TypeError("rules must be StageRules")
        if (rules.first_plan_budget, rules.low_budget, rules.high_budget, rules.max_upgrades) != (97, 97, 165, 1):
            raise ValueError("Pilot protocol requires first97, low97, high165, one upgrade")
        for key, value in asdict(rules).items():
            if key.endswith("_m") and (not math.isfinite(value) or value <= 0):
                raise ValueError(("Invalid rule threshold", key))
        self.rules = rules
        self.reset()

    @property
    def rule_config(self):
        return {"version": RULES_VERSION, **asdict(self.rules)}

    def reset(self):
        self.next_plan_index = 0
        self.upgrade_count = 0
        self.trigger_plan_index = None
        self.previous = None
        self.initial_position = None

    def decide(self, snapshot, plan_index):
        if isinstance(plan_index, bool) or plan_index != self.next_plan_index:
            raise ValueError(("Stage decision must occur once per sequential plan", plan_index, self.next_plan_index))
        known = _validate_state(snapshot)
        acquire_sides, transport_sides = [], []
        metrics = {}
        if known:
            current = snapshot["object"]["pose"]["p"]
            roles = set(snapshot["object_contact_roles"])
            if plan_index == 0:
                self.initial_position = list(current)
            if self.previous is not None:
                # Cross-episode or cross-object history must never be reused.
                if snapshot["task"] != self.previous["task"] or snapshot["object"]["name"] != self.previous["object"]["name"]:
                    raise ValueError("Stage history belongs to a different task/object; reset required")
                prev_pos = self.previous["object"]["pose"]["p"]
                prev_roles = set(self.previous["object_contact_roles"])
                metrics["object_displacement_m"] = _distance(current, prev_pos)
                metrics["height_above_initial_m"] = (float(current[2]) - float(self.initial_position[2])) if self.initial_position is not None else None
                metrics["sides"] = {}
                for side in ("left", "right"):
                    tcp = snapshot["robot"][side]["tcp_world_pose"][:3]
                    prev_tcp = self.previous["robot"][side]["tcp_world_pose"][:3]
                    distance = _distance(tcp, current)
                    progress = _distance(prev_tcp, prev_pos) - distance
                    hand_role = side + "_gripper"
                    new_contact = hand_role in roles and hand_role not in prev_roles
                    sustained_contact = hand_role in roles and hand_role in prev_roles
                    approach = distance <= self.rules.near_object_m and progress >= self.rules.approach_progress_m
                    acquire = "table" in roles and (new_contact or approach)
                    elevated = metrics["height_above_initial_m"] is not None and metrics["height_above_initial_m"] >= self.rules.lifted_above_initial_m
                    free_of_named_support = not (roles & {"table", "target", "ground"})
                    # Unknown environmental contacts cannot be assumed free.
                    unknown_partner = any(not set(p["roles"]) for p in snapshot.get("object_contact_partners", []))
                    transport = (sustained_contact and elevated and free_of_named_support and not unknown_partner
                                 and metrics["object_displacement_m"] >= self.rules.transport_progress_m)
                    if acquire:
                        acquire_sides.append(side)
                    if transport:
                        transport_sides.append(side)
                    metrics["sides"][side] = {"tcp_object_distance_m": distance,
                                             "distance_progress_m": progress,
                                             "new_gripper_contact": new_contact,
                                             "sustained_gripper_contact": sustained_contact,
                                             "near_and_approaching": approach}
            self.previous = deepcopy(snapshot)
        else:
            # A missing observation breaks temporal continuity; no inferred
            # contact onset or sustained grasp is created across the gap.
            self.previous = None
        eligible = {"acquire_once": bool(acquire_sides), "transport_once": bool(transport_sides)}
        phase = ("acquire_proxy" if acquire_sides else "transport_proxy" if transport_sides
                 else "other" if known else "unknown")
        budget, triggered, selected_hand = 97, False, None
        if plan_index == 0:
            reason = "first_plan_fixed97"
        elif not known or not metrics:
            reason = "unknown_or_insufficient_history"
        elif self.arm == "fixed97":
            reason = "fixed97_control"
        elif self.upgrade_count:
            reason = "single_upgrade_already_used"
        elif eligible[self.arm]:
            budget, triggered = 165, True
            selected_hand = (acquire_sides if self.arm == "acquire_once" else transport_sides)[0]
            self.upgrade_count = 1
            self.trigger_plan_index = int(plan_index)
            reason = "first_eligible_" + self.arm
        else:
            reason = "no_eligible_stage"
        result = {"rules_version": RULES_VERSION, "arm": self.arm, "plan_index": int(plan_index),
                  "budget": budget, "phase": phase, "rule": reason, "triggered": triggered,
                  "upgrade_used": bool(self.upgrade_count), "upgrade_count": self.upgrade_count,
                  "trigger_plan_index": self.trigger_plan_index, "selected_hand": selected_hand,
                  "eligible": eligible, "eligible_hands": {"acquire_once": acquire_sides, "transport_once": transport_sides},
                  "metrics": metrics, "state_known": known}
        self.next_plan_index += 1
        return result
