"""Validate canonical controls and replay both selectors on independent archived observations."""
import ast
import hashlib
import json
import sys
from pathlib import Path

from primitive import ARMS, ROOT, TASKS, Primitive, masks

REF = ROOT.parent / "acs50_noprefix_10scenes_20261126_v1"
STAGE = ROOT.parent / "cross_task_stage_sr_20261125_v1"
sys.path.insert(1,str(REF))
from common import cases, episode_path, load_episode, pair_path, read, sha, write
from primitive_router import Router

for file in ROOT.glob("*.py"):
    ast.parse(file.read_text())
source = read(REF/"SCHEDULES.json")["shared50"]
bank = read(ROOT/"bank/SCHEDULES.json")
assert bank["calibration"]["table_sha256"] == source["table_sha256"]
assert masks()[97]["mask"] == source["mask"]
for n,spec in masks().items():
    mask = spec["mask"]
    digest = hashlib.sha256(json.dumps(mask,separators=(",",":")).encode()).hexdigest()
    assert digest==spec["mask_sha256"] and sum(row.count(False) for row in mask)==n
    assert not any(mask[0]) and not any(mask[-1]) and all(False in r for r in mask)
previous = ROOT.parent/"primitive_low70_shared50_20261129_v1"
previous_bank = read(previous/"bank/SCHEDULES.json")
assert previous_bank["calibration"]["table_sha256"] == bank["calibration"]["table_sha256"]
assert previous_bank["constraints"] == bank["constraints"]
assert previous_bank["by_budget"]["97"]["mask"] == masks()[97]["mask"]
assert masks()[68]["calls_per_step"] == [30] + [1]*8 + [30]
controls = []
counts = {}
for task in TASKS:
    for spec in cases(task):
        if spec["arm"] != "shared50":
            continue
        idx = spec["case_id"]
        episode = load_episode(task,"search",idx)
        assert episode is not None
        controls.append(dict(task=task,scene=spec["scene_id"],seed=episode["scene_seed"],
            success=episode["success"],base_sha256=sha(episode_path(task,"search",idx)),
            pair_sha256=sha(pair_path(task,idx))))
    counts[task] = []
    for path in sorted((STAGE/"runs"/task/"search/episodes").glob("*.json")):
        episode=read(path)
        if episode["case"]["arm"]!="stage_budget":
            continue
        for arm in ARMS:
            selector=Primitive(task,arm)
            router=Router.__new__(Router)
            router.warming=False
            router.bank=masks()
            router.loops={n:(lambda budget=n:budget) for n in masks()}
            router.reset({"arm":arm})
            high=[]
            for i,p in enumerate(episode["plans"]):
                dec=selector.select(p["stage_observation"],i)
                router.prepare_decision(i,dec)
                assert router()==dec["budget"] and router.last["mask_sha256"]==masks()[dec["budget"]]["mask_sha256"]
                if dec["budget"]==97:
                    assert dec["primitive"]["status"]=="inside"
                    high.append(i+1)
            counts[task].append(dict(scene=episode["canonical_scene_id"],arm=arm,plans97=high,
                               state=selector.status if arm!="fixed68" else None))
    assert len(counts[task])==4
assert len({(r["task"],r["scene"]) for r in controls})==40
assert controls == read(previous/"controls.json")
write(ROOT/"controls.json",controls)
write(ROOT/"offline_check.json",counts)
for task in TASKS:
    last = read(previous/"offline_check.json")[task]
    assert [(r["scene"],r["plans97"]) for r in counts[task]] == [(r["scene"],r["plans97"]) for r in last]
print("Verified all 40 archived controls. Reference masks:",{n:s["mask_sha256"] for n,s in masks().items()})
print(counts)
