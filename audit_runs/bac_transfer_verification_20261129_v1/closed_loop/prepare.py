"""Seal the two timing interventions and existing native paired evaluator."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parents[1]
SOURCE = AUDITS / "bac50_10scenes_20261126_v1"
EXP = AUDITS / "full_bac50_sr_20261125_v1"
JOINT = AUDITS / "acs50_joint_20261129_v1"
sys.path.insert(1, str(EXP))
from intervention import ARMS, entries


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(file, value):
    if file.exists():
        assert file.read_bytes() == value, file
    else:
        with file.open("xb") as out:
            out.write(value)


def record(name, value):
    freeze(ROOT/name, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def route(name, edits=()):
    s = (SOURCE/name).read_text()
    for a,b in edits:
        assert s.count(a) == 1, (name, a)
        s = s.replace(a,b)
    freeze(ROOT/name,s.encode())


def setup():
    spec = read(SOURCE/"PROTOCOL.json")
    bank = read(EXP/"SCHEDULES.json")
    assert spec["schedule_bank_sha256"] == sha(EXP/"SCHEDULES.json")
    tasks = sorted(spec["tasks"])[:12]
    assert tasks == sorted(bank["by_task"])[:12]
    spec.update(tasks=tasks, arms=list(ARMS), scenes_per_task=2, maximum_rollouts=48,
                selection="first 12 tasks alphabetically from the 50-task roster; scene IDs 0 and 1",
                task_seed_starts={task:spec["task_seed_starts"][task] for task in tasks})
    record("PROTOCOL.json",spec)
    oldcases = read(SOURCE/"CASES.json")["tasks"]
    cases = {task:[dict(c, arm=ARMS[c["case_id"]%2]) for c in oldcases[task] if c["scene_id"] in (0,1)]
             for task in tasks}
    assert len({(t,c["scene_id"]) for t,v in cases.items() for c in v}) == 24
    record("CASES.json", {"tasks":cases})
    expected = read(ROOT.parent/"causal/PROTOCOL.json")["schedule_counts"]
    by_task = {task:entries(bank["by_task"][task]) for task in tasks}
    for task, arms in by_task.items():
        for arm, rec in arms.items():
            work = rec["workload"]
            assert work["mask_sha256"] == expected[task][arm]["digest"]
            assert work["refreshed_submodules"] == expected[task][arm]["calls"]
    record("SCHEDULES.json",dict(parent_bank_sha256=sha(EXP/"SCHEDULES.json"),by_task=by_task))
    route("common.py",[
        ("AUDITS = ROOT.parent","AUDITS = ROOT.parents[1]"),
        ("ARMS = ('full300', 'bac75')","from intervention import ARMS"),
        ("return read(EXPERIMENT/'SCHEDULES.json')","return read(ROOT/'SCHEDULES.json')"),
        ("    from bac_workload import workload_for_arm\n    return workload_for_arm(arm, bank()['by_task'][task] if arm=='bac75' else None)",
         "    return bank()['by_task'][task][arm]['workload']")])
    route("budget_router.py",[
        ("EXPERIMENT = Path(__file__).resolve().parent.parent",
         "ROOT = Path(__file__).resolve().parent\nEXPERIMENT = ROOT.parents[1] / 'full_bac50_sr_20261125_v1'"),
        ("with (EXPERIMENT/'SCHEDULES.json').open() as source:", "with (ROOT/'SCHEDULES.json').open() as source:"),
        ("json.load(source)['by_task'][os.environ['SR_TASK']]", "json.load(source)['by_task'][os.environ['SR_TASK']][os.environ['SR_ARM']]"),
        ("self.workload = workload_for_arm('bac75', entry)","self.workload = entry['workload']"),
        ("assert decision['arm'] == 'bac75'","assert decision['arm'] == os.environ['SR_ARM']"),
        ("arms={'bac75':measured}", "arms={self.case['arm']:measured}")])
    route("sr_adapter.py",[("    if arm == 'bac75':","    if arm in protocol()['arms']:"),
                            ("'compiled full BAC ACS plus BUA'", "'same compiled BACLoop; post-BUA timing intervention'")])
    route("runner.py",[("        from reuse import import_if_identical\n        for c in cases(task):\n            if c['scene_id'] in published and c['arm'] == arm and c['scene_id'] < 2:\n                import_if_identical(task, c)\n","")])
    route("eval_paired.py")
    route("runtime_env.sh")
    for filename in ("cohort.py","native_recovery.py"):
        source = (SOURCE/filename).resolve()
        path = ROOT/filename
        if not path.is_symlink():
            path.symlink_to(source)
        assert path.resolve() == source
    cohort = read(JOINT/"COHORT.json")["tasks"]
    scene_dir = Path(spec["scene_source"])
    refs = {}
    for task in tasks:
        refs[task] = []
        for i in (0,1):
            pairkey = sha(scene_dir/task/f"{i:04d}.json")
            assert pairkey == cohort[task][i]["pair_sha256"]
            paths = {a: SOURCE/"runs"/task/"search/episodes"/f"{2*i+j:04d}.json" for j,a in enumerate(("full300","bac75"))}
            pointer = JOINT/"reuse/shared97"/task/f"{i:04d}.json"
            if pointer.is_file():
                ref = read(pointer)
                shared = Path(ref["source"])
                assert sha(shared) == ref["source_sha256"]
            else:
                shared = JOINT/"runs/shared97"/task/"episodes"/f"{i:04d}.json"
            paths["shared97"] = shared
            hashes = {arm:read(path)["plans"][0]["input_sha256"] for arm,path in paths.items()}
            assert len(set(hashes.values())) == 1
            for arm,p in paths.items():
                episode = read(p)
                assert episode["pair_sha256"] == pairkey and episode["case"]["arm"] in (arm,"shared50")
                if arm == "bac75":
                    assert all(plan["mask_sha256"] == bank["by_task"][task]["mask_sha256"] for plan in episode["plans"])
                if arm == "shared97":
                    assert all(plan["mask_sha256"] == "de04f9b909dbe685c08218e6dc819e788a802dc7d0e497c9bc1cef68bb11c1b3" for plan in episode["plans"])
            refs[task].append(dict(scene=i, pair_sha256=pairkey, plan0_input=hashes["bac75"],
                           sources={a:dict(file=str(p),sha256=sha(p),success=read(p)["success"]) for a,p in paths.items()}))
    record("REFERENCES.json",refs)
    prior = read(SOURCE/"MANIFEST.json")["files"]
    assert all(sha(Path(p)) == d for p,d in prior.items())
    files = {ROOT/n for n in ("prepare.py","intervention.py","common.py","budget_router.py","sr_adapter.py","runner.py","eval_paired.py","runtime_env.sh","worker.py","submit.py","analyze.py","PROTOCOL.json","CASES.json","SCHEDULES.json","REFERENCES.json","cohort.py","native_recovery.py")}
    files.update((SOURCE/"MANIFEST.json", EXP/"SCHEDULES.json", ROOT.parent/"causal/PROTOCOL.json",
                  EXP/"bac_workload.py", AUDITS/"full_bac_20261021_v1/bac_runtime.py"))
    files.update(Path(p) for p in prior)
    record("MANIFEST.json",dict(files={str(p):sha(p) for p in sorted(files)},same_backend_as=str(SOURCE)))
    print("Static validation passed: 24 frozen pairs, 48 new episodes, both mask hashes match the offline study.",flush=True)


if __name__=="__main__":
    setup()
