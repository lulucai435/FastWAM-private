import json
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
ROUTES = ROOT
SOURCE = ROOT.parent / "acs50_10scenes_20261126_v1"
BANK_FILE = ROOT / "SCHEDULES.json"
SKILLS = {
    "handover": ("handover_mic","handover_block","put_bottles_dustbin"),
    "press": ("click_alarmclock","click_bell","press_stapler"),
    "align": ("place_mouse_pad","hanging_mug","rotate_qrcode","place_fan")}
SKILL = {t:k for k,v in SKILLS.items() for t in v}
START = {t:171700000+200000*i for i,t in enumerate(SKILL)}
BUDGET = dict(fixed68=68,local97=97,local150=150,local200=200,local250=250,local300=300,random300=300)
ARMS = tuple(BUDGET)
PILOT = 100
def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, allow_nan=False)
    os.replace(f.name, path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def protocol():
    return dict(tasks=list(START), task_seed_starts=START, scenes_per_task=PILOT+1,
                seed_stride=1000, max_seed_candidates=500)

def source_manifest():
    return sha(ROOT/"CODE.sha256")

def pair_path(task, scene):
    return ROOT/"pairs"/task/f"{scene:04d}.json"

def outdir(arm, task):
    return ROOT/"runs"/arm/task

def receipt(arm, task, scene):
    return outdir(arm, task)/"episodes"/f"{scene:04d}.json"

@lru_cache(None)
def bank(task, arm):
    assert task in START and arm in ARMS
    rows = {int(k): v for k,v in read(BANK_FILE).items()}
    assert set(rows)==set(BUDGET.values())
    for b,r in rows.items():
        assert sum(step.count(False) for step in r['mask'])==b
        assert r['mask_sha256']==hashlib.sha256(json.dumps(r['mask'],separators=(',',':')).encode()).hexdigest()
    return rows

def check_decision(arm,index,decision,high_count):
    assert decision['arm']==arm and decision['plan_index']==index
    assert decision['budget'] in (68, BUDGET[arm])
    assert index or decision['budget']==68

def validate(ep):
    task, arm, scene = ep["task"],ep["arm"],ep["episode_id"]
    assert ep["pair_sha256"]==sha(pair_path(task,scene))
    assert ep["source_manifest_sha256"]==source_manifest() and ep["schedules_sha256"]==sha(BANK_FILE)
    plans=ep['plans']
    assert len(plans)==ep['replans']>0 and type(ep['success']) is bool
    high=[]
    for i,p in enumerate(plans):
        check_decision(arm,i,p['decision'],0)
        assert p['planning_index']==i and p['layer_calls']==p['budget']==p['decision']['budget']
        assert p['mask_sha256']==bank(task,arm)[p['budget']]['mask_sha256']
        if p['budget']!=68:
            high.append(i)
    assert (not high or high==list(range(high[0],high[0]+len(high))))
    if arm=='fixed68':
        return
    if arm=='random300':
        from intervention import reference
        assert ep['random_reference']==reference(task,scene,ep['pair_sha256'])
        ref=ep['random_reference']
        assert sha(receipt('local300',task,scene))==ref['sha256']
        assert high==[i for i in ref['indices'] if i<len(plans)]
        return
    assert high==[i for i,p in enumerate(plans) if p['decision']['eligible']]
    base=read(receipt("fixed68",task,scene))
    prior=base["plans"]
    stop=high[0] if high else len(plans)
    assert all(plans[j][k]==prior[j][k] for j in range(stop) for k in ("input_sha256","action_sha256")), "prefix mismatch"
    if high:
        assert stop==next(i for i,p in enumerate(prior) if p['decision']['eligible'])
        assert prior[stop]["input_sha256"]==plans[stop]["input_sha256"] and prior[stop]["decision"]["eligible"]
    else:
        assert not any(p['decision']['eligible'] for p in prior)
        assert len(plans)==len(prior) and ep["success"]==base["success"]
