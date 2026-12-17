"""Pin the existing terminal-corrected pilot backend to the canonical 50 x 10 cohort."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
PILOT = AUDITS / "bac_transfer_verification_20261129_v1/closed_loop"
EXP = AUDITS / "full_bac50_sr_20261125_v1"
BASE = AUDITS / "bac50_10scenes_20261126_v1"
JOINT = AUDITS / "acs50_joint_20261129_v1"
sys.path.insert(1, str(EXP))
ARM = "author_terminal"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, data):
    if path.is_file():
        assert path.read_bytes() == data, path
    else:
        with path.open("xb") as out:
            out.write(data)


def record(name, data):
    freeze(ROOT / name, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def route(name, edits=()):
    source = (PILOT / name).read_text()
    for old, new in edits:
        assert source.count(old) == 1, (name, old)
        source = source.replace(old, new)
    freeze(ROOT / name, source.encode())


def prepare():
    for name in ("cohort.py", "native_recovery.py", "eval_paired.py", "runtime_env.sh", "runner.py", "intervention.py"):
        route(name)
    route("sr_adapter.py", [("    from analyze import report\n    report()\n", "")])
    route("budget_router.py", [("ROOT.parents[1]", "ROOT.parent")])
    route("common.py", [
        ("AUDITS = ROOT.parents[1]", "AUDITS = ROOT.parent"),
        ("from intervention import ARMS", "ARMS = ('author_terminal',)"),
        ("    path = episode_path(task, index)\n    if not path.is_file():",
         "    from receipt import locate\n    path, parent_manifest, source_index = locate(task, index, episode_path(task, index))\n    if not path.is_file():"),
        ("r['manifest_sha256'] == sha(ROOT/'MANIFEST.json')", "r['manifest_sha256'] == sha(parent_manifest)"),
        ("(task, index, case)\n", "(task, source_index, dict(case, case_id=source_index))\n"),
    ])
    from intervention import entries
    spec = read(BASE / "PROTOCOL.json")
    cohort = read(JOINT / "COHORT.json")
    parents = read(EXP / "SCHEDULES.json")["by_task"]
    expected = read(PILOT.parent / "causal/PROTOCOL.json")["schedule_counts"]
    tasks = spec["tasks"]
    assert sorted(set(tasks)) == sorted(cohort["tasks"]) == sorted(parents) and len(tasks) == 50
    assert spec["schedule_bank_sha256"] == sha(EXP / "SCHEDULES.json")
    spec.update(arms=[ARM], maximum_rollouts=500,
                bac_backend="per-task full BAC post-BUA with all 90 branches refreshed at the final step")
    record("PROTOCOL.json", spec)
    table = {}
    cases = {}
    original = read(BASE / "CASES.json")["tasks"]
    for task in tasks:
        row = entries(parents[task])[ARM]
        target = expected[task][ARM]
        assert not any(row["mask"][-1]) and row["workload"]["mask_sha256"] == target["digest"]
        assert row["workload"]["refreshed_submodules"] == target["calls"]
        table[task] = {ARM: row}
        cases[task] = []
        assert len(cohort["tasks"][task]) == spec["scenes_per_task"] == 10
        for i, canonical in enumerate(cohort["tasks"][task]):
            pair = Path(spec["scene_source"]) / task / f"{i:04d}.json"
            assert sha(pair) == canonical["pair_sha256"] and read(pair)["scene_seed"] == canonical["seed"]
            source = original[task][2*i]
            assert source["scene_id"] == canonical["scene"] == i
            cases[task].append(dict(source, arm=ARM, case_id=i))
    record("CASES.json", {"tasks": cases})
    record("SCHEDULES.json", {"parent_bank_sha256": spec["schedule_bank_sha256"], "by_task": table})
    record("COHORT.json", cohort)
    pilot_seal = read(PILOT / "MANIFEST.json")["files"]
    assert all(sha(Path(p)) == digest for p, digest in pilot_seal.items())
    frozen = ROOT / "PILOT_REUSE.json"
    if not frozen.exists():
        refs = read(PILOT / "REFERENCES.json")
        reuse = {}
        for path in sorted((PILOT / "runs").glob("*/search/episodes/*.json")):
            old = read(path)
            if old["case"]["arm"] != ARM:
                continue
            task, i = old["task"], old["canonical_scene_id"]
            ref = refs[task][i]
            assert old["episode_id"] == 2*i and path.stem == f"{2*i:04d}"
            assert ref["pair_sha256"] == old["pair_sha256"] == cohort["tasks"][task][i]["pair_sha256"]
            assert old["plans"][0]["input_sha256"] == ref["plan0_input"]
            reuse[f"{task}/{i}"] = {"path": str(path), "sha256": sha(path), "plan0_input": ref["plan0_input"]}
        record("PILOT_REUSE.json", reuse)
    files = set(Path(p) for p in pilot_seal)
    files.update((PILOT/"MANIFEST.json", JOINT/"COHORT.json", JOINT/"submit.py", JOINT/"worker.py",
                  JOINT/"jobs/bac75/CREATE_ATTEMPT.json", JOINT/"jobs/bac75/job_verified.json"))
    # Cluster status of the old job is mutable; its rigid resource template is checked at submit time.
    files.remove(JOINT/"jobs/bac75/job_verified.json")
    files.update(ROOT.glob("*.py"))
    files.update(ROOT/name for name in ("runtime_env.sh","PROTOCOL.json","CASES.json","COHORT.json",
                                          "SCHEDULES.json","PILOT_REUSE.json"))
    record("MANIFEST.json", {"files": {str(p): sha(p) for p in sorted(files)}})
    from common import load_episode, verify
    verify()
    for key, pointer in read(frozen).items():
        task, idx = key.split("/")
        checked = load_episode(task, int(idx))
        assert checked["plans"][0]["input_sha256"] == pointer["plan0_input"]
    counts = [table[t][ARM]["workload"]["refreshed_submodules"] for t in tasks]
    print("Verified:", len(tasks), "tasks x 10 scenes;", len(read(frozen)), "strictly reused;",
          500-len(read(frozen)), "new rollouts;", min(counts), "to", max(counts), "branch calls per plan")


if __name__ == "__main__":
    prepare()
