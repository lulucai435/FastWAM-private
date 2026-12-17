"""Finite C0 pipeline. This entrypoint never submits a cluster job itself."""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.libero.verify_future_prior_gate import verify, manifest_files, sha256
from experiments.libero.run_future_prior_pipeline import ASSETS, phase_spec, manager_command as e16_manager_command, save_json

E16_SOURCE_SHA = "b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7"
RECORDER_ARGUMENT = "            execution_steps=int(cfg.EVALUATION.replan_steps),\n"


def verify_inherited_probe(smoke, e16_source, source):
    """Reuse v2 evidence only for unchanged model/probe code, not the new decoder.

    The sole allowed evaluator edit explicitly passes E to the recorder. Decoder
    evidence is a NEW runtime gate in the residual stage; it is not inherited.
    """
    old_gate = verify(smoke, e16_source)
    old_manifest, old_files = manifest_files(e16_source / "SOURCE_MANIFEST.json", verify_root=e16_source)
    current, files = manifest_files(source / "SOURCE_MANIFEST.json", verify_root=source)
    if old_manifest["content_sha256"] != E16_SOURCE_SHA:
        raise ValueError("Not the reviewed immutable E16 source")
    protected = {name for name in old_files if name.startswith(("src/", "configs/model/", "configs/data/", "configs/task/"))}
    protected.update(("experiments/libero/future_prior_probe.py", "experiments/libero/validate_future_prior_probe.py"))
    if any(files.get(name) != old_files[name] for name in protected):
        raise ValueError("Model/preprocessing/probe changed; old GPU evidence cannot be reused")
    name = "experiments/libero/eval_libero_single.py"
    evaluator = (source / name).read_text()
    if evaluator.count(RECORDER_ARGUMENT) != 1 or evaluator.replace(RECORDER_ARGUMENT, "") != (e16_source / name).read_text():
        raise ValueError("Evaluator changed beyond the explicit recorder E argument")
    name = "experiments/libero/future_prior_collection.py"
    for function in ("collect_four_probes", "as_float_array", "copy_images"):
        definitions = []
        for root in (e16_source, source):
            module = ast.parse((root / name).read_text())
            definitions.append(ast.dump(next(node for node in module.body
                if isinstance(node, ast.FunctionDef) and node.name == function), include_attributes=False))
        if definitions[0] != definitions[1]:
            raise ValueError(f"Previously measured probe collection changed: {function}")
    return {"source_sha256": current["content_sha256"], "inherited_probe_gate": old_gate,
            "unchanged_protected_files": len(protected), "evaluator_only_adds_recorder_E_argument": True,
            "decoder_runtime_gate_still_required": True, "does_not_authorize_submission": True}


def manager_command(source, assets, output, phase):
    result = e16_manager_command(source, assets, output, phase)
    if result.count("EVALUATION.replan_steps=16") != 1:
        raise ValueError("Unexpected inherited manager command")
    result[result.index("EVALUATION.replan_steps=16")] = "EVALUATION.replan_steps=12"
    result.append("FUTURE_PRIOR.protocol=e12_partial_rgb")
    return result


def verify_outputs(output, tasks, trials):
    residual = json.loads((output / "residuals/RESIDUALS_COMPLETE.json").read_text())
    analysis = json.loads((output / "analysis/ANALYSIS_COMPLETE.json").read_text())
    summary = json.loads((output / "analysis/summary.json").read_text())
    if residual["schema"] != "future-prior-residuals-e12-v1" or analysis["schema"] != "future-prior-analysis-e12-v1":
        raise ValueError("Wrong output protocol")
    expected = {(suite, task, ep) for suite, task in tasks for ep in range(trials)}
    actual = [(row["suite"], row["task"], row["episode"]) for row in residual["episode_inventory"]]
    if len(actual) != len(expected) or set(actual) != expected or residual["episodes"] != len(expected):
        raise ValueError("Fixed episode coverage changed")
    if (summary["episodes"] != len(expected) or summary["episode_inventory"] != residual["episode_inventory"]
            or summary["successes"] != sum(row["success"] for row in residual["episode_inventory"])):
        raise ValueError("Success/episode summary changed")
    if residual["transitions"] < 2 or residual["transitions"] != analysis["transitions"] or residual["transitions"] != summary["transitions"]:
        raise ValueError("Insufficient/inconsistent transitions")
    if residual["rows"] != 4 * residual["transitions"]:
        raise ValueError("Missing probe seed rows")
    if analysis["source_manifest_sha256"] != sha256(output / "residuals/RESIDUALS_COMPLETE.json"):
        raise ValueError("Analysis source hash mismatch")
    expected_tasks = {f"{suite}/task{task}" for suite, task in tasks}
    from experiments.libero.future_prior_e12 import REPRESENTATIONS, SIGNALS
    for rep in REPRESENTATIONS:
        for signal in SIGNALS:
            metric = summary["representations"][rep]["metrics"][signal]
            if set(metric["per_task"]) != expected_tasks:
                raise ValueError("Task missing from analysis")
            if set(metric["seed_stability"]["single_seed_metrics"]) != {"0", "1", "2", "3"}:
                raise ValueError("Seed missing from analysis")
        controls = summary["representations"][rep]["wrong_future_pairing"]
        for scope in ("global", "within_task"):
            if controls[scope]["permutations"] != 32 or len(controls[scope]["runs"]) != 32:
                raise ValueError("Wrong mismatch count")
    artifacts = {f"analysis/{name}": digest for name, digest in analysis["artifacts"].items()}
    for name in ("analysis/ANALYSIS_COMPLETE.json", "residuals/RESIDUALS_COMPLETE.json", "residuals/DECODER_INDEXING.json", "residuals/transitions_by_seed.csv"):
        artifacts[name] = sha256(output / name)
    for name, digest in artifacts.items():
        path = output / name
        if not path.resolve().is_relative_to(output.resolve()) or sha256(path) != digest:
            raise ValueError("Changed/escaping artifact")
    for name in ("failed_tasks.txt", "pending_tasks.txt"):
        path = output / "collection/.worker_pool" / name
        if not path.is_file() or path.read_text().strip():
            raise ValueError("Collection worker pool incomplete")
    return {"episodes": len(expected), "successes": summary["successes"], "transitions": summary["transitions"],
            "artifacts": artifacts, "pipeline_outputs_verified": True,
            "scientific_conclusion_reviewed": False, "experiment_C0_complete": False}


def verify_pilot(pilot, source_sha):
    marker = json.loads((pilot / "PILOT_COMPLETE.json").read_text())
    if (marker["phase"] != "pilot" or marker["source_sha256"] != source_sha
            or marker["pipeline_outputs_verified"] is not True or marker["episodes"] != 1):
        raise ValueError("No matched-source completed C0 pilot")
    checked = verify_outputs(pilot, [("libero_10", 0)], 1)
    if marker["artifacts"] != checked["artifacts"]:
        raise ValueError("Pilot artifact manifest changed")
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "assets", "smoke", "e16-source", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    source, assets, output = args.source.resolve(), args.assets.resolve(), args.output.resolve()
    if source != ROOT:
        raise ValueError("Run from the supplied immutable snapshot")
    gate = verify_inherited_probe(args.smoke.resolve(), args.e16_source.resolve(), source)
    task_file, tasks, trials = phase_spec(source, args.phase)
    if args.phase == "full":
        if args.pilot is None:
            parser.error("Full C0 needs a passed same-source pilot and separate submission authorization")
        verify_pilot(args.pilot.resolve(), gate["source_sha256"])
    elif args.pilot is not None:
        parser.error("Pilot does not consume another pilot")
    output.mkdir(parents=True, exist_ok=False)
    for name, digest in ASSETS.items():
        print(f"HASHING_ASSET {name}", flush=True)
        if sha256(assets / name) != digest:
            raise ValueError(f"Released asset mismatch: {name}")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Exactly one visible GPU is required")
    free, total = torch.cuda.mem_get_info()
    if free < 60000 * 1024 ** 2:
        raise ValueError("Need at least 60000 MiB free GPU memory")
    runtime = {"phase": args.phase, "started_at": time.time(), "gate": gate,
               "gpu": torch.cuda.get_device_name(0), "gpu_free_bytes": free, "gpu_total_bytes": total,
               "torch": torch.__version__, "cuda": torch.version.cuda, "assets": ASSETS,
               "tasks": tasks, "fixed_initial_states": list(range(trials)), "stages": [],
               "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,uuid", "--format=csv"], text=True)}
    save_json(output / "runtime.json", runtime)
    shutil.copy2(source / "SOURCE_MANIFEST.json", output / "SOURCE_MANIFEST.json")
    env = os.environ.copy()
    env["FASTWAM_SOURCE_COMMIT"] = json.loads((source / "SOURCE_MANIFEST.json").read_text())["base_commit"]

    def run(stage, command):
        print(json.dumps({"stage_started": stage, "command": command}), flush=True)
        record = {"stage": stage, "command": command, "started_at": time.time(), "status": "running"}
        runtime["stages"].append(record)
        save_json(output / "runtime.json", runtime)
        with (output / f"{stage}.log").open("x") as log:
            result = subprocess.run(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
        record.update(seconds=time.time() - record["started_at"], returncode=result.returncode,
                      status="passed" if result.returncode == 0 else "failed")
        save_json(output / "runtime.json", runtime)
        result.check_returncode()
        print(f"STAGE_COMPLETED {stage}", flush=True)

    run("normal_full_policy_E12_collection", manager_command(source, assets, output, args.phase))
    run("causal_decoder_indexing_and_residuals", [sys.executable, "experiments/libero/build_future_prior_e12_residuals.py",
        "--collection", str(output / "collection"), "--config", str(output / "collection/manager_config.yaml"),
        "--vae", str(assets / "models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"),
        "--tasks", str(task_file), "--episodes-per-task", str(trials), "--output", str(output / "residuals")])
    run("descriptive_temporal_analysis", [sys.executable, "experiments/libero/analyze_future_prior_e12.py",
        "--residuals", str(output / "residuals"), "--output", str(output / "analysis")])
    result = {**verify_outputs(output, tasks, trials), "phase": args.phase,
              "source_sha256": gate["source_sha256"], "finished_at": time.time()}
    save_json(output / ("PILOT_COMPLETE.json" if args.phase == "pilot" else "FULL_PIPELINE_COMPLETE.json"), result)
    print(json.dumps({k: result[k] for k in ("phase", "episodes", "successes", "transitions", "pipeline_outputs_verified")}), flush=True)


if __name__ == "__main__":
    main()
