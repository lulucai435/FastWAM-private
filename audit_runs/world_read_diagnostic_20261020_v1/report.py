"""Aggregate diagnostic evidence, without promoting an oracle to a deployable result."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np


def build_report(out):
    from run_diagnostic import ROOT, read, valid_state, verify
    digest=verify()
    states=read(ROOT/"inputs.json")["states"]
    groups=defaultdict(list)
    mechanism=defaultdict(list)
    for state in states:
        folder=out/"states"/f"state_{state['id']:03d}"
        assert valid_state(folder,state,digest), folder
        split="discovery" if state["episode_rank"]==0 else "heldout_episode"
        for row in read(folder/"interventions.json"):
            groups[split,row["kind"],row.get("schedule","single_grid"),row["mode"]].append(row["rmse"])
        with np.load(folder/"metrics.npz") as data:
            for key in ("video","action","video_weighted","action_weighted",
                        "joint","query","residual","ffn_residual"):
                v=data[key+"_relative_l2"][:,np.arange(9),np.arange(1,10)]
                mechanism[split,key].extend(v.flatten().tolist())
            v=data["video_weighted_relative_l2"][:,np.arange(9),np.arange(1,10)]
            a=data["action_weighted_relative_l2"][:,np.arange(9),np.arange(1,10)]
            mechanism[split,"video_weighted_more_stable_fraction"].append(float((v<a).mean()))
    summary={"interventions":[],"mechanism":[]}
    lines=["# Fixed-world read diagnostic", "",
        "Scope: frozen BF16 FastWAM, RoboTwin H32/N10/sigma shift 5; 36 discovery + 36 held-out episode states.",
        "The same 12 tasks occur in both groups. These inputs were used in earlier research; this is not unseen-task or blind-test evidence.",
        "No training, SR, optimized-kernel latency, or end-to-end speedup is measured.",
        "Fresh-alpha variants recompute the video scores and are oracle diagnostics.",
        "All attention interventions add a reference decomposition delta to the native attention result.",
        "Every diagnostic computes extra work; equal site counts are NOT equal FLOPs or latency.",
        "Whole-layer reuse also skips context attention and FFN, whereas attention-only reuse does not.", "",
        "## Final action RMSE against the identical native eager trajectory", "",
        "| Split | Kind | Schedule | Reused component | N | Mean | P90 |",
        "|---|---|---|---|---:|---:|---:|"]
    for (split,kind,schedule,mode),values in sorted(groups.items()):
        row=dict(split=split,kind=kind,schedule=schedule,mode=mode,n=len(values),
                 mean=float(np.mean(values)),p90=float(np.quantile(values,.9)))
        summary["interventions"].append(row)
        lines.append(f"|{split}|{kind}|{schedule}|{mode}|{len(values)}|{row['mean']:.7f}|{row['p90']:.7f}|")
    lines+=["","## Adjacent-step relative L2 changes (equal weight per state, layer and pair)","",
            "| Split | Component | Mean | Median | P90 |","|---|---|---:|---:|---:|"]
    for (split,key),values in sorted(mechanism.items()):
        row=dict(split=split,component=key,mean=float(np.mean(values)),
                 median=float(np.median(values)),p90=float(np.quantile(values,.9)))
        summary["mechanism"].append(row)
        lines.append(f"|{split}|{key}|{row['mean']:.6f}|{row['median']:.6f}|{row['p90']:.6f}|")
    lines+=["","## Interpretation boundaries","",
        "- Lower relative drift alone is not causal evidence of greater cache safety. Read it together with single-point interventions.",
        "- Compare video fresh-alpha with video partition to expose dependence on refreshed normalization weights.",
        "- Compare video-only with joint-attention reuse, then compare against whole-layer Global ACS.",
        "- A worse oracle result or an effect confined to discovery inputs is evidence against pursuing this mechanism.",
        "- A favorable result justifies a cheap online predictor and optimized implementation; it does not establish either.",
        "- Single-point grid: steps 3/6/9 × layers 4/14/24; one predeclared discovery state per task, phases balanced.",
        "- All combined schedules are frozen before this study; caches reset for every input.",
        "- Full pair matrices, per-head metrics and individual intervention actions are retained in each state folder."]
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    return summary
