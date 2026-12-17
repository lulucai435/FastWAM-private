"""Freeze a window relative to the first observed left-hand lift in each fixed97 control."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "phase_budget_closed_loop_20261125_v1"
sys.path.insert(0, str(PARENT))
from common import cases, episode_path, load_episode, sha, write

TASK = "handover_block"
included, excluded, scenes = [], [], set()
for index, case in enumerate(cases(TASK)):
    if case["arm"] != "fixed97":
        continue
    episode = load_episode(TASK, "search", index)
    scene = episode["canonical_scene_id"]
    assert scene not in scenes
    scenes.add(scene)
    plans = episode["plans"]
    start_z = plans[0]["stage_observation"]["object"]["pose"]["p"][2]
    event = None
    for number, plan in enumerate(plans, 1):
        state = plan["stage_observation"]
        assert state["valid"] and state["contact_observation"]["complete"]
        roles = state["object_contact_roles"]
        height = state["object"]["pose"]["p"][2]
        if "left_gripper" in roles and "table" not in roles and height - start_z >= 0.02:
            event = number
            break
    if event is None:
        excluded.append(scene)
        continue
    assert event - 3 > 1
    path = episode_path(TASK, "search", index)
    included.append(dict(scene=scene, baseline_case_id=index, baseline_file=str(path),
                         baseline_sha256=sha(path), baseline_success=episode["success"],
                         seed=episode["scene_seed"], event=event, plans150=list(range(event-3,event))))
write(ROOT / "windows.json", dict(task=TASK, default_budget=97, one_based=True,
      event_definition="First pre-plan observation with left gripper contact, no table contact, and object center >= 0.02 m above initial height.",
      excluded_no_lift=excluded, interventions=included))
