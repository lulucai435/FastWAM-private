"""Join the reviewed demonstration phases to the original per-input cosine curves."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent
AUDITS = SOURCE.parent
COLORS = {
    "approach": "#207693", "close": "#d16527", "transport": "#209567",
    "align": "#a27a08", "release": "#9c4c85", "retreat": "#5267bf",
    "handover": "#bf3549", "operate": "#6a6157",
}
NAMES = {
    "approach": "空手接近", "close": "闭爪／建立操作", "transport": "持物抬升／搬运",
    "align": "放置对位／下降", "release": "松爪／释放", "retreat": "撤离",
    "handover": "双臂交接", "operate": "工具／关节操作",
}


def get_plans():
    raw = pd.read_csv(SOURCE/"raw_table_comparison/ALL_PLANS_RAW_SIMILARITY.csv")
    scores = pd.read_csv(SOURCE/"PLANS.csv").rename(columns={"episode_index": "episode", "task_index": "task"})
    keys = ["episode", "task", "plan", "frame"]
    plans = raw.merge(scores, on=keys, validate="one_to_one")
    assert len(raw) == len(scores) == len(plans) == 457
    native = json.loads((AUDITS/"task_terminal97_all50_20261125_v1/TASK_BLOCKS.json").read_text())
    block_to_task = {b: t for t, blocks in native["native_to_blocks"].items() for b in blocks}
    segments = pd.read_csv(OUT/"segments.csv")
    episodes = json.loads((AUDITS/"global_dynamic_cache_20261025_v1/COHORT.json").read_text())["episodes"]
    paths = {e["episode_index"]: e["parquet_path"] for e in episodes}
    annotated = []
    for eid, group in plans.groupby("episode", sort=True):
        group = group.sort_values("plan").copy()
        task = block_to_task[eid // native["episodes_per_block"]]
        tab = pq.read_table(paths[eid], columns=["observation.state", "frame_index", "episode_index"])
        q = np.array(tab["observation.state"].to_pylist())
        assert set(tab["episode_index"].to_pylist()) == {eid}
        assert np.array_equal(tab["frame_index"].to_numpy(), np.arange(len(q)))
        assert np.array_equal(group.frame, np.arange(0, len(q), 8))
        assert np.array_equal(group.plan, np.arange(1, len(group) + 1))
        seg = segments[segments.task.eq(task)]
        assert seg.end_plan.is_monotonic_increasing and seg.end_plan.is_unique and seg.end_plan.iloc[-1] == len(group)
        labels = seg.iloc[np.searchsorted(seg.end_plan, group.plan)]
        group["native_task"] = task
        for col in ("phase", "detail"):
            group[col] = labels[col].to_numpy()
        group["primitive_zh"] = group.phase.map(NAMES)
        assert group.primitive_zh.notna().all()
        group["end_frame"] = np.minimum(group.frame + 8, len(q)-1)
        for side, col in [("left", 6), ("right", 13)]:
            group[f"{side}_gripper_start"] = q[group.frame, col]
            group[f"{side}_gripper_end"] = q[group.end_frame, col]
        aperture = q[group.end_frame][:, [6, 13]] - q[group.frame][:, [6, 13]]
        group["opening_gt_0p2"] = aperture.max(axis=1) > .2
        group["closing_gt_0p2"] = aperture.min(axis=1) < -.2
        group["phase_edge"] = (group.phase.ne(group.phase.shift()) | group.phase.ne(group.phase.shift(-1)))
        group["phase_start"] = group.phase.ne(group.phase.shift())
        for metric in ["mean_cosine", "adjacent_mean_cosine", "score97"]:
            rank = group[metric].rank(method="min")
            group[metric+"_rank"] = rank.astype(int)
            group[metric+"_bottom20"] = rank <= np.ceil(len(group)*.20)
        group["raw_minus_episode_mean"] = group.mean_cosine - group.mean_cosine.mean()
        annotated.append(group)
    return pd.concat(annotated, ignore_index=True)


def plot(plans):
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), sharey=True, layout="constrained")
    for ax, (task, g) in zip(axes.flat, plans.groupby("native_task", sort=False)):
        ax.plot(g.plan, g.mean_cosine, color="#687178", lw=1.2)
        ax.axhline(g.loc[g.mean_cosine_bottom20, "mean_cosine"].max(), ls=":", color="#787878", lw=1)
        for label, s in g.groupby("phase"):
            ax.scatter(s.plan, s.mean_cosine, s=24, color=COLORS[label], zorder=3)
        p = g.loc[g.mean_cosine.idxmin()]
        ax.scatter(p.plan, p.mean_cosine, s=72, facecolor="none", edgecolor="#111111", zorder=4)
        ax.set_title(task, loc="left", fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
    fig.supylabel("Mean residual cosine across denoising steps")
    legend = [Line2D([], [], marker="o", ls="", color=c, label=p) for p,c in COLORS.items()]
    fig.suptitle("Action phase by plan index in each demonstration (plan 1 = frame 0)", fontsize=16)
    fig.legend(handles=legend, loc="outside lower center", ncol=8, frameon=False)
    fig.savefig(OUT/"curves.png", dpi=155)
    plt.close(fig)


def frame_index(plans):
    episodes = json.loads((AUDITS/"global_dynamic_cache_20261025_v1/COHORT.json").read_text())["episodes"]
    videos = {e["episode_index"]: e["video_paths"][0] for e in episodes}
    with PdfPages(OUT/"frame_index.pdf") as pdf:
        for eid, g in plans.groupby("episode"):
            requested = set(g.frame)
            with av.open(videos[eid]) as video:
                images = {i: frame.to_image().resize((256, 192))
                          for i, frame in enumerate(video.decode(video=0)) if i in requested}
            assert images.keys() == requested
            for start in range(0, len(g), 24):
                page = g.iloc[start:start+24]
                fig, axes = plt.subplots(6, 4, figsize=(10, 13), layout="constrained")
                for ax in axes.flat:
                    ax.axis("off")
                for ax, r in zip(axes.flat, page.itertuples()):
                    ax.imshow(images[r.frame])
                    marker = " *" if r.mean_cosine_bottom20 else ""
                    ax.set_title(f"P{r.plan}  {r.phase}  {r.mean_cosine:.4f}{marker}",
                                 fontsize=10, color=COLORS[r.phase])
                fig.suptitle(f"{page.native_task.iloc[0]}  |  episode {eid}  |  plans {page.plan.iloc[0]}–{page.plan.iloc[-1]}\n"
                             "Image = window start.  * = lowest fifth within this episode.", fontsize=13)
                pdf.savefig(fig, dpi=100)
                plt.close(fig)


if __name__ == "__main__":
    plans = get_plans()
    plans.to_csv(OUT/"plans.csv", index=False, float_format="%.9g")
    plot(plans)
    frame_index(plans)
    for scope, subset in [
        ("all", plans), ("without plan 1", plans[plans.plan.gt(1)]),
        ("phase interiors", plans[~plans.phase_edge]),
    ]:
        print(scope)
        for phase, g in subset.groupby("phase"):
            by_task = g.groupby("native_task")
            print(phase, len(g),len(by_task), int(g.mean_cosine_bottom20.sum()),
                  round(by_task.raw_minus_episode_mean.mean().mean(),5),
                  int(by_task.raw_minus_episode_mean.mean().lt(0).sum()),
                  int(g.adjacent_mean_cosine_bottom20.sum()), int(g.score97_bottom20.sum()))
    print(plans.loc[plans.groupby("native_task").mean_cosine.idxmin(),
            ["native_task","plan","detail","mean_cosine","left_gripper_start","left_gripper_end",
             "right_gripper_start","right_gripper_end"]].to_string(index=False))
