"""Finite mechanism study on previously used RoboTwin inputs; no SR/speed claim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "action_residual_acs_20261019_v1"
sys.path.insert(1, str(BASE))
import numpy as np
import torch
from protocol import dump, read, sha, fixed_mask, load_schedule
from model_io import load_model, inputs, deviation
from legacy_runtime import adapt_infer, ActionLoop
from runtime import ActionLoop as PreviousResidualLoop
from attention_probe import MODES, temporal_metrics
from probe_runtime import ProbeLoop


def verify():
    manifest = read(ROOT/"manifest.json")
    for name, digest in manifest["files"].items():
        assert sha(ROOT/name) == digest, name
    for name, digest in manifest["base_files"].items():
        assert sha(BASE/name) == digest, name
    return sha(ROOT/"manifest.json")


class Capture:
    def __init__(self, model):
        self.loop = ActionLoop(model)
        self.args = None

    def __call__(self, *args):
        self.args = args
        return self.loop(*args)


def compare(result, reference):
    action = result[0].detach().float().cpu()
    assert torch.isfinite(action).all()
    return deviation(action, reference)


def seal_state(folder, state, manifest_sha):
    names = ["metrics.npz", "checks.json", "interventions.json", "actions.npz"]
    dump(folder/"COMPLETE.json", dict(state_id=state["id"], input_sha=state["observation_sha256"],
        manifest_sha=manifest_sha, files={n:sha(folder/n) for n in names}))


def valid_state(folder, state, manifest_sha):
    if not (folder/"COMPLETE.json").exists():
        return False
    receipt = read(folder/"COMPLETE.json")
    assert receipt["manifest_sha"] == manifest_sha
    assert receipt["state_id"] == state["id"]
    assert receipt["input_sha"] == state["observation_sha256"]
    for name, digest in receipt["files"].items():
        assert sha(folder/name) == digest
    return True


def collect_metrics(loop):
    values = loop.stacked()
    arrays = {}
    for key in ("video", "action", "joint", "query", "video_weighted",
                "action_weighted", "residual", "ffn_residual"):
        for metric, value in temporal_metrics(values[key]).items():
            arrays[f"{key}_{metric}"] = value
    for key in ("alpha", "video_entropy", "action_entropy", "attention_gate", "ffn_gate"):
        x = values[key].flatten(2)
        for name, val in (("mean",x.mean(-1)),("std",x.std(-1,unbiased=False)),
                          ("min",x.amin(-1)),("max",x.amax(-1))):
            arrays[f"{key}_{name}"] = val.numpy()
    for key in ("video", "action", "video_weighted", "action_weighted"):
        # Per-head metrics prevent cancellation across heterogeneous attention heads.
        x = values[key]
        x = x.permute(0,1,3,2,4,5).reshape(10,30*24,-1)
        for metric, value in temporal_metrics(x).items():
            arrays[f"{key}_head_{metric}"] = value.reshape(30,24,*value.shape[1:])
    for metric, value in temporal_metrics(values["alpha"]).items():
        arrays[f"alpha_{metric}"] = value
    return arrays


@torch.inference_mode()
def run_state(model, state, folder, config, manifest_sha):
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cap = Capture(model)
    reference = adapt_infer(model, cap)(**inputs(state))["action"]
    args = cap.args
    traced = ProbeLoop(model, collect=True)
    check = compare(traced(*args), reference)
    assert check["max_abs"] == 0, ("Native observational path changed", check)
    # Fail closed if decomposition has major mask/layout errors, not BF16 rounding.
    reconstruction = traced.local
    maximum = max(r["reconstruction_relative_l2"] for r in reconstruction)
    assert maximum < .05, ("Attention decomposition inaccurate", maximum)
    arrays = collect_metrics(traced)
    np.savez_compressed(folder/"metrics.npz", **arrays)
    del arrays, traced
    plans = {"fixed50":fixed_mask(50),
             "global50":load_schedule(ROOT/"global_50.json")[0]}
    actions = {"native":reference.numpy()}
    rows = []

    def evaluate(label, mode, mask, kind, **extra):
        dump(folder.parent.parent/"CURRENT.json", dict(state=state["id"], stage=label,
                                                       time=time.time()))
        probe = ProbeLoop(model, mode=mode, mask=mask)
        result = probe(*args)
        error = compare(result, reference)
        actions[label] = result[0].float().cpu().numpy()
        rows.append(dict(label=label, mode=mode, kind=kind,
            state_id=state["id"], task_index=state["task_index"], phase=state["rollout_phase"],
            episode_rank=state["episode_rank"], interventions=int(np.asarray(mask).sum()),
            local=probe.local, **extra, **error))
        print("INTERVENTION", state["id"], label, error["rmse"], flush=True)

    # Predeclared sites, not selected from the trace or its error.
    if state["id"] in config["single_point_ids"]:
        for step in config["single_point_steps"]:
            for layer in config["single_point_layers"]:
                mask=np.zeros((10,30),dtype=bool); mask[step,layer]=True
                for mode in MODES:
                    evaluate(f"single_t{step}_l{layer}_{mode}",mode,mask,"single",
                             step=step,layer=layer,anchor_step=step-1)
    for name, mask in plans.items():
        for mode in MODES:
            evaluate(f"{name}_{mode}",mode,mask,"combined",schedule=name)
        previous = PreviousResidualLoop(model, mask=mask)(*args)
        assert np.array_equal(previous[0].float().cpu().numpy(), actions[f"{name}_layer"]), \
            "Whole-layer control differs from previous residual ACS implementation"
    # Independent second invocation proves per-input cache reset.
    repeat = ProbeLoop(model, mode="video_partition", mask=plans["global50"])
    first = repeat(*args)
    second = repeat(*args)
    assert torch.equal(first,second), "Cache contamination across calls"
    assert np.array_equal(first[0].float().cpu().numpy(),actions["global50_video_partition"])
    # Native after all interventions confirms immutable KV/input buffers.
    after = compare(ActionLoop(model)(*args),reference)
    assert after["max_abs"] == 0, "Intervention mutated native inputs"
    np.savez_compressed(folder/"actions.npz",**actions)
    dump(folder/"interventions.json",rows)
    dump(folder/"checks.json",dict(state=state, trace_vs_native=check,
        native_after_interventions=after, repeated_cache_reset_exact=True,
        reconstruction=reconstruction, elapsed_seconds=time.time()-started,
        diagnostic_only=True, speed_measured=False, sr_measured=False))
    seal_state(folder,state,manifest_sha)
    model._audit_runner=None
    print("STATE_COMPLETE",state["id"],time.time()-started,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--attempt",required=True)
    p.add_argument("--resume-from",type=Path)
    a=p.parse_args()
    assert a.attempt.replace("-","").replace("_","").isalnum()
    digest=verify()
    out=ROOT/"attempts"/a.attempt
    out.mkdir(parents=True,exist_ok=False)
    config=read(ROOT/"protocol.json")
    dump(out/"ATTEMPT.json",dict(manifest_sha=digest, started=time.time(),
        argv=sys.argv, protocol=config, resume_from=str(a.resume_from) if a.resume_from else None))
    try:
        model,meta=load_model(out)
        dump(out/"runtime.json",meta)
        torch.backends.cuda.matmul.allow_tf32=False
        states=read(ROOT/"inputs.json")["states"]
        # Complete discovery before opening the held-out episodes; no fitting occurs.
        states=sorted(states,key=lambda s:(s["episode_rank"],s["id"]))
        for state in states:
            folder=out/"states"/f"state_{state['id']:03d}"
            if a.resume_from:
                import shutil
                src=a.resume_from/"states"/folder.name
                if valid_state(src,state,digest):
                    shutil.copytree(src,folder)
                    assert valid_state(folder,state,digest)
                    print("IMPORTED",state["id"],flush=True)
                    continue
            run_state(model,state,folder,config,digest)
        from report import build_report
        build_report(out)
        dump(out/"FINISHED.json",dict(manifest_sha=digest,completed=time.time(),
            states=len(states),report_sha256=sha(out/"REPORT.md")))
    except BaseException as e:
        dump(out/"INCOMPLETE.json",dict(error=repr(e),time=time.time()))
        raise


if __name__=="__main__":
    main()
