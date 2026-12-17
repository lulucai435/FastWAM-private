"""Report five methods only on identical canonical scenes with both new arms scored."""
from collections import Counter
import fcntl
from common import ARMS, ROOT, cases, load_episode, protocol, read, write


def report():
    out = ROOT/"results"
    out.mkdir(exist_ok=True)
    with (out/"report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        refs = read(ROOT/"REFERENCES.json")
        counts, by_method = Counter(), Counter()
        complete = []
        for task in protocol()["tasks"]:
            by_scene = {i:{} for i in (0,1)}
            for case in cases(task):
                r = load_episode(task, case["case_id"], artifacts=False)
                if r is None:
                    continue
                scene = r["canonical_scene_id"]
                assert r["pair_sha256"] == refs[task][scene]["pair_sha256"]
                assert r["plans"][0]["input_sha256"] == refs[task][scene]["plan0_input"]
                counts[case["arm"]] += 1
                by_scene[scene][case["arm"]] = r["success"]
            for scene, outcomes in by_scene.items():
                if len(outcomes) == 2:
                    outcomes.update({m:src["success"] for m,src in refs[task][scene]["sources"].items()})
                    by_method.update({m:int(v) for m,v in outcomes.items()})
                    complete.append(dict(task=task,scene=scene,pair=refs[task][scene]["pair_sha256"],outcomes=outcomes))
        write(out/"RESULTS.json",dict(target_paired_scenes=24,complete_new={a:counts[a] for a in ARMS},
              paired=len(complete),success_same_pairs={a:by_method[a] for a in (*ARMS,"full300","bac75","shared97")},
              terminal_only=sum(r["outcomes"][ARMS[0]] and not r["outcomes"][ARMS[1]] for r in complete),
              step2_only=sum(r["outcomes"][ARMS[1]] and not r["outcomes"][ARMS[0]] for r in complete),
              rows=complete))


if __name__=="__main__":
    report()
