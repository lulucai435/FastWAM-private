"""Compare proprioceptive proxies with concurrent physical observations on archived rollouts."""
from collections import Counter
import json
import math
from pathlib import Path
from skill_labels import SkillTracker

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent
STATES = AUDIT / "cross_task_stage_sr_20261125_v1/runs"
STATS = AUDIT.parent / "data/robotwin_h64_assets/release/robotwin_uncond_3cam_384_dataset_stats.json"


def compare():
    stats = json.loads(STATS.read_text())["state"]["default"]
    counts, tasks, episodes = Counter(), set(), 0
    for path in sorted(STATES.glob("*/search/episodes/*.plans.jsonl")):
        task = path.parents[2].name
        tracker = SkillTracker(task)
        last, starting_z = None, None
        eligible = False
        for line in path.open():
            plan = json.loads(line)
            state = plan["stage_observation"]
            q = plan["proprio"][0]
            raw = [v * (s+1e-8) + m for v,s,m in zip(q,stats["global_std"],stats["global_mean"])]
            label = tracker.observe(raw)
            if not state or not state["valid"] or not state["contact_observation"]["complete"]:
                last = None
                continue
            eligible = True
            pos = state["object"]["pose"]["p"]
            if starting_z is None:
                starting_z = pos[2]
            roles = set(state["object_contact_roles"])
            hands = roles.intersection({"left_gripper", "right_gripper"})
            unsupported = not roles.intersection({"table", "ground", "target"})
            both = len(hands) == 2
            moving = (last is not None and len(hands) == 1 and hands == last[0] and unsupported
                      and pos[2] >= starting_z + .02 and math.dist(pos, last[1]) >= .005)
            if label == "transport_proxy":
                counts["transport_calls"] += 1
                counts["transport_one_hand_held"] += len(hands) == 1
                counts["transport_moving_lifted_object"] += moving
            if label == "handover_proxy":
                counts["handover_calls"] += 1
                counts["handover_both_hands_touching_object"] += both
            last = hands, pos
        if eligible:
            episodes += 1
            tasks.add(task)
    return dict(episodes=episodes, tasks=len(tasks), **counts)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
