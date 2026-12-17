"""Complete the frozen independent demo split with the original RGB/proprio pipeline."""
import json
from pathlib import Path

import torch

from decode_data import SelectedRobotVideoDataset, decode_observation, load_dataset

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "task_terminal97_all50_20261125_v1"


def main():
    cohort = json.loads((SOURCE / "COHORT.json").read_text())
    out = ROOT / "inputs" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    records = [r for r in cohort["episodes"] if r["split"] == "validation"]
    reused = {}
    for path in sorted((SOURCE / "inputs/validation").glob("*/INPUTS.json")):
        for row in json.loads(path.read_text()):
            reused[row["episode_index"], row["frame_index"]] = row
    missing = [r for r in records if any((r["episode_index"], f) not in reused for f in r["frames"])]
    if missing:
        dataset, source, starts = load_dataset(cohort, missing, out)
        noise = torch.randn((1, 32, 14), generator=torch.Generator().manual_seed(42)).numpy()
    results = []
    for r in records:
        ep = r["episode_index"]
        for frame in r["frames"]:
            row = reused.get((ep, frame))
            if row is None:
                row = decode_observation(dataset, source, starts[ep], r, frame, out, noise)
            results.append(row)
        if len(results) % 90 == 0:
            print("validation demo states", len(results), flush=True)
    assert len(results) == len({(r["episode_index"], r["frame_index"]) for r in results}) == 900
    tmp = out / "INPUTS.tmp"
    tmp.write_text(json.dumps(results, indent=2) + "\n")
    tmp.replace(out / "INPUTS.json")


if __name__ == "__main__":
    main()
