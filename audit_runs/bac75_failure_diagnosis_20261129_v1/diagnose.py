"""Compare the frozen schedules and define equal-cost interventions for layer 3."""
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


OUT = Path(__file__).resolve().parent
AUDITS = OUT.parent
BAC = AUDITS / "full_bac50_sr_20261125_v1"
BANK = AUDITS / "acs50_joint_20261129_v1" / "bank" / "SCHEDULES.json"
BRANCHES = ["joint_attention", "instruction_cross_attention", "ffn"]


def digest(mask):
    return hashlib.sha256(json.dumps(mask.tolist(), separators=(",", ":")).encode()).hexdigest()


def score_by_step(cosine, mask):
    # Every position contributes once, including fresh positions. True means reuse.
    assert not mask[0].any()
    steps = np.arange(10)[:, None]
    last = np.maximum.accumulate(np.where(mask, 0, steps), axis=0)
    return cosine[np.arange(90), steps, last].sum(axis=1, dtype=np.float64)


def make_swaps(mask):
    # All indices in the exported changes are one-based. The donor for each branch
    # is its first refresh after step 1 in the original post-BUA mask.
    late = mask.copy()
    early = mask.copy()
    changes = []
    for i, branch in enumerate(BRANCHES):
        col = 6 + i  # Layer 3 has submodule columns 6..8 (zero-based).
        if not mask[9, col]:
            continue
        assert mask[1, col]
        donor = int(np.flatnonzero(~mask[2:9, col])[0] + 2)
        for variant, destination in ((early, 1), (late, 9)):
            variant[donor, col] = True
            variant[destination, col] = False
        changes.append({"branch": branch, "drop_step": donor + 1})
    for variant in (late, early):
        assert np.array_equal(variant.sum(axis=0), mask.sum(axis=0))
        assert (variant != mask).sum() == 2 * len(changes)
    assert not late[9, 6:9].any()
    return {"source_sha256": digest(mask), "changes": changes, "late_sha256": digest(late),
            "early_sha256": digest(early)}


def draw(counts, shared):
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 6.6), layout="constrained", sharey=True)
    for ax, matrix, title in zip(axs, [counts, shared], ["BAC75 after BUA (50-task mean)", "Shared fixed 97"]):
        im = ax.imshow(matrix.T, aspect="auto", cmap="Blues", origin="lower",
                       extent=(0.5, 10.5, 0.5, 30.5), vmin=0, vmax=3, interpolation="nearest")
        ax.add_patch(Rectangle((9.5, 2.5), 1, 1, fill=False, ec="#dc4e00", lw=2.4))
        ax.set(title=title, xlabel="Denoising step", xticks=range(1, 11), yticks=[1, 3, 5, 10, 15, 20, 25, 30])
    axs[0].set_ylabel("Action layer")
    fig.colorbar(im, ax=axs, ticks=range(4), shrink=0.8, label="Refreshed branches per layer (of 3)")
    fig.suptitle("Where the schedule spends its refreshes\nOrange outline: step 10, layer 3")
    fig.savefig(OUT / "refresh_by_layer_step.png", dpi=155)
    plt.close(fig)


def main():
    schedules = json.loads((BAC / "SCHEDULES.json").read_text())["by_task"]
    shared = np.asarray(json.loads(BANK.read_text())["by_budget"]["97"]["mask"], dtype=bool)
    shared_branches = np.repeat(shared, 3, axis=1)
    assert shared.shape == (10, 30) and (~shared).sum() == 97
    rows = {}
    swaps = {}
    cubes = []
    for task, entry in sorted(schedules.items()):
        raw = np.asarray(entry["raw_mask"], dtype=bool)
        mask = np.asarray(entry["mask"], dtype=bool)
        assert mask.shape == raw.shape == (10, 90)
        assert digest(mask) == entry["mask_sha256"] and digest(raw) == entry["raw_mask_sha256"]
        assert not (mask & ~raw).any()
        with np.load(BAC / "calibration/tasks" / task / "STATISTICS.npz") as stats:
            cosine = stats["cosine"]
        assert cosine.shape == (90, 10, 10) and np.allclose(cosine, cosine.swapaxes(1, 2), atol=1e-6)
        fresh = (~mask).reshape(10, 30, 3)
        cubes.append(fresh)
        raw_score = score_by_step(cosine, raw)
        bua_score = score_by_step(cosine, mask)
        shared_score = score_by_step(cosine, shared_branches)
        rows[task] = {"calls_raw": int((~raw).sum()), "calls_bua": int(fresh.sum()),
                      "refreshes_per_step": fresh.sum(axis=(1, 2)).tolist(),
                      "step10_layer3": fresh[-1, 2].astype(int).tolist(),
                      "score_raw": float(raw_score.sum()), "score_bua": float(bua_score.sum()),
                      "score_shared97_positions": float(shared_score.sum()),
                      "bua_minus_shared_by_step": (bua_score - shared_score).tolist()}
        swaps[task] = make_swaps(mask)
    assert len(rows) == 50
    fresh = np.stack(cubes)
    per_step = fresh.sum(axis=(2, 3))
    metrics = {"tasks": len(rows), "branch_order": BRANCHES,
               "mean_refreshes_per_step": per_step.mean(axis=0).tolist(),
               "step10_refresh_range": [int(per_step[:, -1].min()), int(per_step[:, -1].max())],
               "step10_layer3_tasks_fresh_by_branch": fresh[:, -1, 2].sum(axis=0).tolist(),
               "step10_layer3_tasks_all_reuse": int((~fresh[:, -1, 2].any(axis=1)).sum()),
               "shared97_block_refreshes_per_step": (~shared).sum(axis=1).tolist(),
               "mean_scores": {k: np.mean([r[k] for r in rows.values()]) for k in
                               ("score_raw", "score_bua", "score_shared97_positions")},
               "mean_bua_minus_shared_by_step": np.mean([r["bua_minus_shared_by_step"] for r in rows.values()], axis=0).tolist(),
               "tasks_raw_score_above_shared": sum(r["score_raw"] > r["score_shared97_positions"] for r in rows.values()),
               "tasks_bua_score_above_shared": sum(r["score_bua"] > r["score_shared97_positions"] for r in rows.values()),
               "by_task": rows}
    (OUT / "schedule_diagnostics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    protocol = {"layer": 3, "indices": "one-based", "source": str((BAC / "SCHEDULES.json").relative_to(AUDITS)),
                "apply": "For each listed branch drop its donor refresh. Place it at step 10 in late, step 2 in early. All other entries keep their post-BUA values.",
                "by_task": swaps}
    (OUT / "paired_swaps.json").write_text(json.dumps(protocol, indent=2) + "\n")
    draw(fresh.sum(axis=3).mean(axis=0), (~shared) * 3)
    print(json.dumps({k: v for k, v in metrics.items() if k != "by_task"}, indent=2))


if __name__ == "__main__":
    main()
