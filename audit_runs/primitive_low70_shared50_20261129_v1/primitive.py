"""Select up to three upgrades from observations available before the current plan."""
from functools import lru_cache
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ("handover_block", "handover_mic", "move_pillbottle_pad", "move_stapler_pad")
ARMS = ("fixed70", "progress70to97")

@lru_cache(None)
def masks():
    bank = json.loads((ROOT / "bank/SCHEDULES.json").read_text())["by_budget"]
    return {n: bank[str(n)] for n in (70, 97)}

class Primitive:
    def __init__(self, task, arm):
        assert task in TASKS and arm in ARMS
        self.handover = task.startswith("handover_")
        self.arm = arm
        self.status = "waiting"
        self.holder = None
        self.initial_z = None
        self.low_cmd = None
        self.opening = False
        self.upgrades = 0

    def observe(self, state):
        assert state["valid"] and state["contact_observation"]["complete"]
        roles = set(state["object_contact_roles"])
        hands = {side for side in ("left", "right") if side+"_gripper" in roles}
        p = state["object"]["pose"]["p"]
        target = state["target"]["pose"]["p"]
        distance = math.dist(p[:2], target[:2])
        if self.initial_z is None:
            self.initial_z = p[2]
        unsupported = not roles.intersection({"table", "ground", "target"})
        if self.status == "waiting" and len(hands) == 1 and unsupported:
            if p[2] - self.initial_z >= .02:
                self.holder = next(iter(hands))
        start = self.status == "waiting" and self.holder in hands and (
            len(hands) == 2 and unsupported if self.handover else distance <= .10 and unsupported
        )
        if start:
            self.status = "inside"
            self.low_cmd = state["robot"][self.holder]["gripper_command"]
        if self.status == "inside":
            cmd = state["robot"][self.holder]["gripper_command"]
            self.low_cmd = min(self.low_cmd, cmd)
            self.opening |= cmd - self.low_cmd >= .02
            if self.handover:
                receiver = "right" if self.holder == "left" else "left"
                if hands == {receiver} and unsupported:
                    self.status = "completed"
                elif len(hands) != 2 or not unsupported:
                    self.status = "aborted"
            elif self.holder not in hands:
                self.status = "completed" if "target" in roles and distance <= .10 else "aborted"
            elif distance > .10:
                self.status = "aborted"
        return dict(status=self.status, entered=bool(start), holder=self.holder,
                    opening=self.opening, target_contact="target" in roles,
                    hands=sorted(hands), target_xy_distance=distance)

    def select(self, state, index):
        if self.arm == "fixed70":
            return dict(arm=self.arm, policy=self.arm, plan_index=index, budget=70, triggered=False,
                        upgrade_count=0, state_known=False, primitive=None)
        marker = self.observe(state)
        progress = marker["entered"] or marker["opening"] or (not self.handover and marker["target_contact"])
        high = (index > 0 and self.upgrades < 3 and self.status == "inside"
                and progress)
        self.upgrades += int(high)
        return dict(arm=self.arm, policy=self.arm, plan_index=index, budget=97 if high else 70,
                    triggered=high, upgrade_count=self.upgrades, state_known=True, primitive=marker)

class OnlineController:
    def __init__(self, task, arm, env):
        from stage_observer import StageObserver
        self.observer = None if arm == "fixed70" else StageObserver(task)
        self.primitive = Primitive(task, arm)
        self.env = env

    def decide(self, index):
        return self.primitive.select(self.observer.observe(self.env) if self.observer else None, index)
