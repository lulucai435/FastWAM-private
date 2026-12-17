"""Memory-bounded copy of the frozen artifact loader for independent CPU review.
Only storage is changed: arrays are disk-backed rather than stacked in RAM.
Worker outputs and frozen source are never modified.
"""
import csv
import json
import tempfile
from pathlib import Path
import numpy as np
from experiments.libero.future_prior_collection import file_sha256
from experiments.libero.future_prior_e12 import REPRESENTATIONS, SIGNALS, temporal_distances

def load_verified(root):
    manifest = json.loads((root / "RESIDUALS_COMPLETE.json").read_text())
    if tuple(manifest[k] for k in ("schema", "E", "M")) != ("future-prior-residuals-e12-v1", 12, 4):
        raise ValueError("Wrong residual protocol")
    if manifest["realized_offsets"] != [0, 4, 8, 12]:
        raise ValueError("Primary data contains other timestamps")
    for key in ("no_realized_plus16", "no_complete_future_gt_latent", "no_adaptive_intervention"):
        if manifest[key] is not True:
            raise ValueError("Causality/intervention violation")
    for filename, key in (("transitions_by_seed.csv", "table_sha256"), ("DECODER_INDEXING.json", "decoder_indexing_sha256")):
        if file_sha256(root / filename) != manifest[key]:
            raise ValueError("Residual/indexing hash mismatch")
    indexing = json.loads((root / "DECODER_INDEXING.json").read_text())
    if (indexing["passed"] is not True or indexing["primary_indices"] != [1, 2, 3]
            or indexing["primary_offsets"] != [4, 8, 12] or indexing["realized_future_frames_used"] != 0):
        raise ValueError("Missing decoder indexing evidence")
    for source, digest in manifest["sources"].items():
        if file_sha256(Path(source)) != digest:
            raise ValueError(f"Changed raw source: {source}")
    with (root / "transitions_by_seed.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {}
    for row in rows:
        key = (row["suite"], int(row["task"]), int(row["episode"]), int(row["transition_idx"]))
        seed = int(row["probe_seed"])
        if seed in grouped.setdefault(key, {}):
            raise ValueError("Duplicate seed")
        grouped[key][seed] = row
    scratch = Path(tempfile.mkdtemp(prefix="fastwam-c0-recheck-"))
    print(f"RECHECK_SCRATCH {scratch}", flush=True)
    n = manifest["transitions"]
    arrays = {}
    for rep in REPRESENTATIONS:
        spatial = (3, 224, 448) if rep == "rgb" else (48, 14, 28)
        arrays[rep] = {
            kind: np.lib.format.open_memmap(scratch / f"{rep}_{kind}.npy",
                mode="w+", dtype=np.float32, shape=(n, *leading, *spatial))
            for kind, leading in (("predictions", (4, 3)), ("realized", (3,)))
        }
    residuals = {rep: [] for rep in REPRESENTATIONS}
    drifts = {rep: [] for rep in REPRESENTATIONS}
    for index, transition in enumerate(manifest["transition_files"]):
        key = tuple(transition[k] for k in ("suite", "task", "episode", "transition_idx"))
        members = grouped.pop(key)
        if set(members) != {0, 1, 2, 3}:
            raise ValueError("Missing fixed seed")
        path = root / transition["file"]
        if path.resolve().parent != (root / "representations").resolve() or file_sha256(path) != transition["sha256"]:
            raise ValueError("Changed or escaping representation artifact")
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {f"{rep}_{kind}" for rep in REPRESENTATIONS for kind in ("predictions", "realized", "initial")}:
                raise ValueError("Unexpected representation fields")
            for rep in REPRESENTATIONS:
                pred, gt, initial = (data[f"{rep}_{kind}"].copy() for kind in ("predictions", "realized", "initial"))
                spatial = (3, 224, 448) if rep == "rgb" else (48, 14, 28)
                if pred.shape != (4, 3, *spatial) or gt.shape != (3, *spatial) or initial.shape != spatial:
                    raise ValueError("Representation shape/timestamp mismatch")
                values = np.stack([temporal_distances(pred[seed], gt) for seed in range(4)])
                drift = temporal_distances(np.broadcast_to(initial, gt.shape), gt)
                for seed in range(4):
                    row = members[seed]
                    for col, signal in enumerate(SIGNALS):
                        if not np.isclose(float(row[f"{rep}_{signal}"]), values[seed, col], rtol=1e-12, atol=1e-12):
                            raise ValueError("Scalar residual does not match saved representation")
                        if not np.isclose(float(row[f"{rep}_drift_{signal}"]), drift[col], rtol=1e-12, atol=1e-12):
                            raise ValueError("Drift does not match saved representation")
                    for field in ("action_tail_rmse_K4", "action_tail_rmse_full20", "cached_drift_l2", "cached_drift_cos", "cached_drift_rel"):
                        if float(row[field]) != float(transition[field]):
                            raise ValueError("Seed label/drift differs from source transition")
                    if int(row["reliable_lt_0p1"]) != int(float(row["action_tail_rmse_K4"]) < .1):
                        raise ValueError("Wrong fixed threshold")
                residuals[rep].append(values)
                drifts[rep].append(drift)
                arrays[rep]["predictions"][index] = pred
                arrays[rep]["realized"][index] = gt
    if grouped or len(rows) != manifest["rows"] or len(rows) != 4 * manifest["transitions"]:
        raise ValueError("Residual coverage mismatch")
    for rep in REPRESENTATIONS:
        residuals[rep], drifts[rep] = np.stack(residuals[rep]), np.stack(drifts[rep])
        for value in arrays[rep].values():
            value.flush()
    return manifest, residuals, drifts, arrays
