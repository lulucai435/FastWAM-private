"""Check that four official RoboTwin pilot conditions are paired and complete."""
import argparse
import json
from pathlib import Path
import re

ANSI = re.compile(r"\x1b\[[0-9;]*m")
SCORE = re.compile(r"Success rate: (\d+)/(\d+).*current seed: (\d+)")
VARIANTS = ("full", "nonpreferred", "preferred", "random_nonpreferred")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for variant in VARIANTS:
        log = args.output / f"{variant}.log"
        lines = [ANSI.sub("", line) for line in log.read_text().splitlines()]
        audits = [json.loads(line.split("FASTWAM_HORIZON_EPISODE ", 1)[1])
                  for line in lines if "FASTWAM_HORIZON_EPISODE " in line]
        scores = [tuple(map(int, match.groups())) for line in lines
                  if (match := SCORE.search(line))]
        assert len(audits) == len(scores) == 1, (variant, len(audits), len(scores))
        audit = audits[0]
        successes, episodes, seed = scores[0]
        assert episodes == 1 and successes == int(audit["success"])
        assert (audit["action_horizon"], audit["replan_steps"],
                audit["num_inference_steps"], audit["sigma_shift"]) == (32, 24, 10, 5.0)
        trace = json.loads((args.output / variant / "intervention_trace.json").read_text())
        assert trace["variant"] == variant
        assert variant == "full" or trace["planning_calls_with_intervention"] == audit["planning_calls"]
        rows.append(dict(variant=variant, seed=seed, **audit))
    assert len({(x["task"], x["task_config"], x["seed"], x["instruction"]) for x in rows}) == 1
    result = {"passed": True, "scope": "one matched episode per variant; workflow pilot only",
              "results": rows}
    (args.output / "L3_PILOT_COMPLETE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
