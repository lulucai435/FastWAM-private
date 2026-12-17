"""Causal skill proxies evaluated at plan boundaries, in raw RoboTwin joint units."""
import math


SKILLS = ("grasp_lift_proxy", "transport_proxy", "handover_proxy", "release_proxy", "unknown")
HANDOVER_TASKS = {"handover_block", "handover_mic"}


class SkillTracker:
    def __init__(self, task_name):
        self.handover_task = task_name in HANDOVER_TASKS
        self.previous = None
        self.closed = (False, False)
        self.recent = ("unknown", 0)

    def observe(self, raw_state14):
        """Call once per plan, after the previous eight actions and before inference."""
        state = tuple(float(v) for v in raw_state14)
        if len(state) != 14 or not all(math.isfinite(v) for v in state):
            raise ValueError("Expected 14 finite raw joint/gripper coordinates")
        openings = (state[6], state[13])
        if any(v < -0.01 or v > 1.01 for v in openings):
            raise ValueError("Expected gripper commands in [0,1]")
        previous, was = self.previous, self.closed
        now = tuple(v <= 0.3 if v <= 0.3 or v >= 0.7 else
                    (old if previous is not None else v < 0.5)
                    for v, old in zip(openings, was))
        self.previous, self.closed = state, now
        if previous is None:
            return "unknown"
        closing = any(active and not old for active, old in zip(now, was))
        opening = any(old and not active for active, old in zip(now, was))
        transfer = self.handover_task and (
            (all(now) and any(was)) or (sum(was) == sum(now) == 1 and now != was)
            or (all(was) and sum(now) == 1))
        if transfer:
            self.recent = ("handover_proxy", 1)
            return "handover_proxy"
        if opening or closing:
            label = "release_proxy" if opening and not closing else "grasp_lift_proxy"
            if opening and closing:
                label = "unknown"
            self.recent = (label, 1)
            return label
        label, remaining = self.recent
        if remaining:
            self.recent = (label, remaining - 1)
            return label
        if sum(now) == 1:
            first = 0 if now[0] else 7
            motion = max(abs(state[j] - previous[j]) for j in range(first, first + 6))
            if motion >= 0.02:
                return "transport_proxy"
        return "unknown"
