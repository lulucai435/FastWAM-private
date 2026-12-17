"""Seal a new diagnostic without modifying any prior experiment."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"action_residual_acs_20261019_v1"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")


def main():
    assert not (ROOT/"manifest.json").exists(), "Already sealed; create a revision instead"
    states=json.loads((BASE/"INPUTS.json").read_text())["states"]
    states=[s for s in states if s["episode_rank"] in (0,1)]
    assert len(states)==72
    single_ids=[s["id"] for s in states if s["episode_rank"]==0
                and s["id"]%3==s["task_index"]%3]
    assert len(single_ids)==12 and len({s["task_index"] for s in states
                                       if s["id"] in single_ids})==12
    assert [sum(s["rollout_phase"]==phase for s in states if s["id"] in single_ids)
            for phase in ("early","middle","late")]==[4,4,4]
    for s in states:
        assert sha(Path(s["file"]))==s["observation_sha256"]
    dump(ROOT/"inputs.json",dict(states=states))
    dump(ROOT/"protocol.json",dict(
        objective="Test whether video reads can be reused separately from action refinement",
        discovery_states=36, heldout_episode_states=36, tasks=12, H=32,N=10,sigma_shift=5,
        single_point_ids=single_ids, single_point_steps=[3,6,9],single_point_layers=[4,14,24],
        single_point_anchor="previous fully computed step; zero-based indices",
        combined_schedules=["fixed50","global50"],combined_interventions_per_schedule=135,
        modes=["video_fresh_alpha","video_partition","action_fresh_alpha","attention","layer"],
        expected_single_interventions=12*3*3*5,expected_combined_interventions=72*2*5,
        source="Exact frozen source of completed residual ACS audit",
        limitations=["Historical inputs, same tasks across splits", "No unseen-task evaluation",
                     "No SR, training, or latency measurement",
                     "Additive interventions use fresh reference computation; diagnostic-only",
                     "Fresh-alpha modes are oracle diagnostics",
                     "Global50 was fitted on these discovery inputs in the prior experiment",
                     "Equal replacement counts are not equal compute budgets"],
        continuation="Only after mechanism evidence: cheap predictor, optimized runtime, unseen-task SR"))
    source=BASE/"attempts/recovery_20261020_32722aac-a8ab-40cf-9874-f95bee8e6f4c/schedules/global_50.json"
    shutil.copyfile(source,ROOT/"global_50.json")
    dump(ROOT/"submission_plan.json",dict(
        profile="loop",workspace="share-space-01e",pool="computing-cluster-01e-02",
        name="fastwam-world-read-diagnostic-v1",spec="N6lS.Iu.I10.1.8c128g",
        workers=1,gpus=1,cpu=8,memory_gib=128,quota_type="spot",priority="NORMAL",
        image="registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506",
        mounts="01995896-d54c-7816-90b3-0ce73bce9936/L202500128:/data,01995896-d54c-7816-90b3-0ce73bce9936/share-folder:/share",
        command=f"timeout --signal=TERM --kill-after=60s 10800 bash {ROOT}/worker.sh",
        max_running_seconds=10800,retries=0,authorization="可以，你去做吧"))
    names=["attention_probe.py","probe_runtime.py","run_diagnostic.py","report.py","test_probe.py",
           "worker.sh","prepare.py","submit.py","protocol.json","inputs.json","global_50.json",
           "README.md","submission_plan.json"]
    base_names=["model_io.py","protocol.py","legacy_runtime.py","runtime.py","source_manifest.json",
                "experiment_manifest.json","BASE_EXECUTION_MANIFEST.json","INPUTS.json","skip_schedule.json"]
    dump(ROOT/"manifest.json",dict(files={n:sha(ROOT/n) for n in names},
        base_root=str(BASE),base_files={n:sha(BASE/n) for n in base_names}))
    print("SEALED",ROOT,"states",len(states),"single",len(single_ids))


if __name__=="__main__":
    main()
