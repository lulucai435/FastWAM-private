"""Finite, single-GPU E16 pipeline, only after authorized implementation validation.

This does not submit jobs. Invoke from the bounded shell entrypoint on an explicitly
authorized worker. Pilot and full phases are separate attempts and output roots.
"""
from __future__ import annotations

import argparse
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
from experiments.libero.verify_future_prior_gate import CHECKPOINT, STATS, sha256, verify

ASSETS = {
    "libero_uncond_2cam224.pt": CHECKPOINT,
    "libero_uncond_2cam224_dataset_stats.json": STATS,
    "models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors":
        "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996",
    "models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors":
        "d92de679881d38af9c89eff7bb1b6d6c9d96cb2b69831e4027e9ecabdd38eb23",
}
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
ARTIFACTS = ("residuals/RESIDUALS_COMPLETE.json", "residuals/transitions_by_seed.csv",
             "analysis/ANALYSIS_COMPLETE.json", "analysis/summary.json", "analysis/REPORT.md",
             "analysis/transitions_mean4.csv", "analysis/future_residual_vs_tail.png",
             "analysis/current_drift_vs_tail.png", "analysis/per_task_future_residual.png")


def save_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def phase_spec(source: Path, phase: str):
    if phase not in ("pilot", "full"):
        raise ValueError("Unknown phase")
    task_file = source / "experiments/libero" / ("future_prior_preflight_tasks.csv" if phase == "pilot" else "future_prior_tasks.csv")
    tasks = [(suite, int(task)) for suite, task in
             (line.split(",") for line in task_file.read_text().splitlines() if line.strip())]
    expected = [("libero_10", 0)] if phase == "pilot" else [(suite, task) for suite in SUITES for task in range(3)]
    if tasks != expected:
        raise ValueError("Task coverage changed")
    return task_file, tasks, 1 if phase == "pilot" else 3


def verify_pilot(pilot: Path, source_sha: str, smoke_sha: str):
    marker = json.loads((pilot / "PILOT_COMPLETE.json").read_text())
    expected = {"phase": "pilot", "episodes": 1, "collection_source_sha256": source_sha,
                "smoke_result_sha256": smoke_sha, "pipeline_outputs_verified": True}
    if any(marker.get(key) != value for key, value in expected.items()) or marker["transitions"] < 2:
        raise ValueError("Pilot is missing, mismatched or has insufficient transitions")
    if set(marker["artifacts"]) != set(ARTIFACTS):
        raise ValueError("Pilot marker omits required artifacts")
    for relative, digest in marker["artifacts"].items():
        path = pilot / relative
        if not path.resolve().is_relative_to(pilot.resolve()) or sha256(path) != digest:
            raise ValueError("Pilot artifact changed")
    return marker


def manager_command(source: Path, assets: Path, output: Path, phase: str):
    task_file, _, trials = phase_spec(source, phase)
    return [sys.executable, "experiments/libero/run_libero_manager.py", "task=libero_uncond_2cam224_1e-4",
            f"ckpt={assets / 'libero_uncond_2cam224.pt'}", "seed=42", "mixed_precision=bf16",
            f"EVALUATION.dataset_stats_path={assets / 'libero_uncond_2cam224_dataset_stats.json'}",
            f"EVALUATION.num_trials={trials}", "EVALUATION.num_steps_wait=30", "EVALUATION.replan_steps=16",
            "EVALUATION.binarize_gripper=true", "EVALUATION.use_action_ensembler=false",
            "EVALUATION.visualize_future_video=false", "EVALUATION.num_inference_steps=10",
            "EVALUATION.sigma_shift=5.0", "EVALUATION.text_cfg_scale=1.0", "EVALUATION.rand_device=cpu",
            "EVALUATION.compile_action_infer=true", "EVALUATION.tiled=false",
            f"EVALUATION.output_dir={output / 'collection'}", "AUDIT.enabled=false",
            "ORACLE_DYNAMIC_N.enabled=false", "ADAPTIVE_INTEGRATION.enabled=false", "FUTURE_PRIOR.enabled=true",
            "FUTURE_PRIOR.probe_seeds=[0,1,2,3]", "MULTIRUN.num_gpus=1", f"MULTIRUN.task_file={task_file}"]


def verify_pipeline_outputs(output: Path, tasks: list, trials: int):
    residuals = json.loads((output / "residuals/RESIDUALS_COMPLETE.json").read_text())
    analysis = json.loads((output / "analysis/ANALYSIS_COMPLETE.json").read_text())
    summary = json.loads((output / "analysis/summary.json").read_text())
    expected_episodes = len(tasks) * trials
    if residuals["episodes"] != expected_episodes or summary["episodes"] != expected_episodes:
        raise ValueError("Episode count mismatch")
    if residuals["transitions"] != analysis["transitions"] or summary["transitions"] != residuals["transitions"]:
        raise ValueError("Transition count mismatch")
    if residuals["transitions"] < 2 or residuals["rows"] != 4 * residuals["transitions"]:
        raise ValueError("Missing M4 residual rows or insufficient pilot transitions")
    if (analysis["summary_sha256"] != sha256(output / "analysis/summary.json")
            or analysis["source_manifest_sha256"] != sha256(output / "residuals/RESIDUALS_COMPLETE.json")
            or residuals["table_sha256"] != sha256(output / "residuals/transitions_by_seed.csv")):
        raise ValueError("Analysis/residual artifact digest mismatch")
    expected_tasks = {f"{suite}/task{task}" for suite, task in tasks}
    for metric in ("R_l2", "R_cos", "R_rel"):
        if set(summary["metrics"][metric]["per_task"]) != expected_tasks:
            raise ValueError("Some requested tasks have no analyzed transitions")
    artifacts = {}
    for relative in ARTIFACTS:
        path = output / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing artifact: {relative}")
        artifacts[relative] = sha256(path)
    failed = output / "collection/.worker_pool/failed_tasks.txt"
    pending = output / "collection/.worker_pool/pending_tasks.txt"
    if not failed.is_file() or failed.read_text().strip() or not pending.is_file() or pending.read_text().strip():
        raise ValueError("Worker pool is incomplete or reported a task failure")
    return {"pipeline_outputs_verified": True, "episodes": expected_episodes,
            "transitions": residuals["transitions"], "artifacts": artifacts,
            "scientific_conclusion_reviewed": False, "experiment_B_complete": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--smoke", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("pilot", "full"))
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    source, assets, output = args.source.resolve(), args.assets.resolve(), args.output.resolve()
    if source != ROOT:
        raise ValueError("Entrypoint must execute from the supplied immutable source")
    # All admission checks precede GPU model loading or simulator construction.
    implementation = verify(args.smoke.resolve(), source)
    task_file, tasks, trials = phase_spec(source, args.phase)
    if args.phase == "full":
        if args.pilot is None:
            parser.error("Full run requires a completed independent E16 pilot")
        verify_pilot(args.pilot.resolve(), implementation["collection_source_sha256"], implementation["smoke_result_sha256"])
    elif args.pilot is not None:
        parser.error("Pilot phase does not consume a previous pilot")
    output.mkdir(parents=True, exist_ok=False)
    for relative, expected in ASSETS.items():
        print(f"HASHING_ASSET {relative}", flush=True)
        if sha256(assets / relative) != expected:
            raise ValueError(f"Unexpected model asset: {relative}")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible GPU is required")
    free, total = torch.cuda.mem_get_info()
    if free < 60000 * 1024 ** 2:
        raise RuntimeError("Expected at least 60000 MiB free for released-model collection")
    runtime = {"phase": args.phase, "started_at": time.time(), "implementation_gate": implementation,
               "gpu": torch.cuda.get_device_name(0), "gpu_free_bytes": free, "gpu_total_bytes": total,
               "torch": torch.__version__, "cuda": torch.version.cuda, "assets": ASSETS,
               "tasks": tasks, "fixed_initial_states": list(range(trials)), "stages": []}
    runtime["nvidia_smi"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,uuid", "--format=csv"], text=True)
    save_json(output / "runtime.json", runtime)
    shutil.copy2(source / "SOURCE_MANIFEST.json", output / "SOURCE_MANIFEST.json")
    env = os.environ.copy()
    env["FASTWAM_SOURCE_COMMIT"] = json.loads((source / "SOURCE_MANIFEST.json").read_text())["base_commit"]

    def run(stage, command):
        started = time.time()
        print(json.dumps({"stage_started": stage, "command": command}), flush=True)
        stage_record = {"stage": stage, "started_at": started, "status": "running", "command": command}
        runtime["stages"].append(stage_record)
        save_json(output / "runtime.json", runtime)
        with (output / f"{stage}.log").open("x") as log:
            process = subprocess.run(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
        stage_record.update(seconds=time.time() - started, returncode=process.returncode,
                            status="passed" if process.returncode == 0 else "failed")
        save_json(output / "runtime.json", runtime)
        process.check_returncode()
        print(f"STAGE_COMPLETED {stage}", flush=True)

    run("normal_full_policy_collection", manager_command(source, assets, output, args.phase))
    run("causal_realized_video_latents", [sys.executable, "experiments/libero/build_future_prior_residuals.py",
        "--collection", str(output / "collection"), "--config", str(output / "collection/manager_config.yaml"),
        "--vae", str(assets / "models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"),
        "--tasks", str(task_file), "--episodes-per-task", str(trials), "--output", str(output / "residuals")])
    run("descriptive_analysis_and_controls", [sys.executable, "experiments/libero/analyze_future_prior.py",
        "--residuals", str(output / "residuals"), "--output", str(output / "analysis")])
    result = {**verify_pipeline_outputs(output, tasks, trials), "phase": args.phase,
              "collection_source_sha256": implementation["collection_source_sha256"],
              "smoke_result_sha256": implementation["smoke_result_sha256"], "finished_at": time.time()}
    save_json(output / ("PILOT_COMPLETE.json" if args.phase == "pilot" else "FULL_PIPELINE_COMPLETE.json"), result)
    print(json.dumps({"phase": args.phase, "episodes": result["episodes"], "transitions": result["transitions"],
                      "pipeline_outputs_verified": True, "scientific_conclusion_reviewed": False}), flush=True)


if __name__ == "__main__":
    main()
