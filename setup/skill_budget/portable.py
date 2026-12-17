"""Create a self-contained local run directory. Never modify the SCO snapshot."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from fetch import FILES, HERE, digest, check_extracted

AUDIT = HERE.parents[1] / "audit_runs"
SRC = AUDIT / "skill_budget_v2_20261217"
FAST = AUDIT / "next_wam_20261022_v1/fastwam_source"
ACS = "acs50_10scenes_20261126_v1"
HOME = Path(os.environ["FW_HOME"]).resolve()
INPUT = HOME / "inputs"
BASE = HOME / "local"
RUN = BASE / SRC.name
ROBOT = BASE / ACS / "robotwin_root"
PY = sys.executable
CU = HOME / "curobo"
PATHS = [ACS, "world_action_temporal_20261110_v1", "world_action_value_probe_20261108_v2",
         "action_residual_acs_20261019_v1", "dynamic_budget_value_20261103_v1",
         "global_dynamic_cache_20261025_v1", "world_read_diagnostic_20261020_v1",
         "video_refresh_20261021_v1", "action_residual_acs_20261019_v1/source/src"]


def inputs():
    for rel, item in FILES.items():
        if item["group"] in {"release", "models"}:
            p = INPUT / rel
            if not p.is_file() or p.stat().st_size != item["size"]:
                raise FileNotFoundError(f"Missing or incomplete {p}. Run setup.sh models")
    check_extracted(INPUT, "simulator")
    if not (CU / "src/curobo/__init__.py").exists():
        raise FileNotFoundError("Run setup.sh env first")


def make_assets():
    ext = INPUT / "extracted_simulator"
    assets = ROBOT / "assets"
    assets.mkdir()
    for name in ("objects", "background_texture"):
        (assets / name).symlink_to(ext / name, target_is_directory=True)
    # Generate machine-specific YAML only in the local robot root.
    emb = assets / "embodiments"
    shutil.copytree(ext / "embodiments", emb)
    templates = list(emb.rglob("*_tmp.yml"))
    if not templates:
        raise FileNotFoundError("No embodiment templates")
    for p in templates:
        body = p.read_text().replace("${ASSETS_PATH}", str(ROBOT)).replace("$ASSETS_PATH", str(ROBOT))
        p.with_name(p.name.replace("_tmp.yml", ".yml")).write_text(body)


def prepare():
    inputs()
    if RUN.exists():
        validate()
        return
    BASE.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=BASE, prefix="prepare-"))
    for key in ("next_wam_20261022_v1", "corrected_budget_sr_20261109_v1", "cross_task_budget_pilot_20261119_v1"):
        link = BASE / key
        if not link.exists():
            link.symlink_to(AUDIT / key, target_is_directory=True)
        if link.resolve() != (AUDIT / key).resolve():
            raise ValueError(f"Use a separate FW_HOME for this checkout: {link}")
    if not ROBOT.exists():
        ROBOT.mkdir(parents=True)
        for name in ("script", "envs", "policy", "description", "task_config"):
            source = (AUDIT / ACS / "robotwin_root" / name).resolve(strict=True)
            (ROBOT / name).symlink_to(source, target_is_directory=True)
    if not (ROBOT / "assets").exists():
        make_assets()
    if not (ROBOT / "assets/embodiments/aloha-agilex/curobo_left.yml").exists():
        raise RuntimeError("Incomplete local robot assets, move local/ aside and retry")
    for f in SRC.glob("*.py"):
        if f.name not in ("submit_v2.py", "prepare.py"):
            shutil.copy2(f, temp / f.name)
    shutil.copy2(SRC / "SCHEDULES.json", temp)
    for f in SRC.glob("*.json"):
        cfg = json.loads(f.read_text())
        if not isinstance(cfg, dict) or "task_name" not in cfg:
            continue
        for k in ("ckpt_setting", "dataset_stats_path"):
            cfg[k] = str(INPUT / "release" / Path(cfg[k]).name)
        cfg["sim_cfg_path"] = str(FAST / "configs/sim_robotwin.yaml")
        (temp / f.name).write_text(json.dumps(cfg, indent=2))
    # The archived jobs pin their hardware for comparability. Only the
    # isolated port permits other GPUs. Retain BF16 and numerical gates.
    p = temp / "sr_adapter.py"
    src = p.read_text()
    old = "assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)"
    if src.count(old) != 1:
        raise RuntimeError("Unexpected hardware guard")
    p.write_text(src.replace(old, "assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()"))
    (temp / "runtime_env.sh").write_text('#!/usr/bin/env bash\nexec "$FW_PYTHON" -B "$@"\n')
    files = sorted(f for f in temp.iterdir() if f.is_file())
    records = [f"{digest(f)}  {RUN / f.name}\n" for f in files]
    for line in (SRC / "CODE.sha256").read_text().splitlines():
        h, name = line.split("  ", 1)
        if "/cache/" in name or f"/{SRC.name}/" in name:
            continue
        target = AUDIT / name.split("/audit_runs/", 1)[1]
        if digest(target) != h:
            raise ValueError(f"Source mismatch: {target}")
        records.append(f"{h}  {target}\n")
    (temp / "CODE.sha256").write_text("".join(records))
    temp.rename(RUN)
    validate()


def validate():
    for line in (RUN / "CODE.sha256").read_text().splitlines():
        h, path = line.split("  ", 1)
        if digest(Path(path)) != h:
            raise RuntimeError(f"Local run changed: {path}")
    subprocess.run([PY, "-B", str(RUN / "preflight.py")], check=True)


def environment():
    env = os.environ.copy()
    paths = [RUN, AUDIT] + [AUDIT / s for s in PATHS] + [CU / "src"]
    env.update(FW_PYTHON=PY, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONUNBUFFERED="1",
               PATH=str(Path(PY).parent) + os.pathsep + env["PATH"],
               DIFFSYNTH_MODEL_BASE_PATH=str(INPUT / "models"), DIFFSYNTH_SKIP_DOWNLOAD="true",
               TOKENIZERS_PARALLELISM="false", SR_METHOD="search", SR_ARM="fixed68",
               ROLLOUT_ATTEMPT=str(time.time_ns()), TORCHINDUCTOR_COMPILE_THREADS="2",
               OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", MAX_JOBS="2")
    env["SR_OUTPUT"] = str(HOME / "logs" / env["ROLLOUT_ATTEMPT"])
    Path(env["SR_OUTPUT"]).mkdir(parents=True)
    extensions = HOME / "extensions"
    extensions.mkdir(exist_ok=True)
    env["TORCH_EXTENSIONS_DIR"] = str(extensions)
    return env


def main():
    action = sys.argv[1]
    if action == "report":
        subprocess.run([PY, "-B", str(RUN / "report.py")], check=True)
        print((RUN / "PROGRESS_ZH.md").read_text())
        return
    with (HOME / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        print("Local run:", RUN, flush=True)
        if action == "prepare":
            return
        env = environment()
        if not shutil.which("nvcc", path=env["PATH"]):
            raise RuntimeError("CUDA toolkit missing. Install CUDA 12.8 devel or use Docker")
        subprocess.run([PY, "-B", str(HERE / "gpu_check.py")], env=env, cwd=RUN, check=True)
        if action == "check":
            return
        if action == "smoke":
            task = sys.argv[2] if len(sys.argv) > 2 else "handover_mic"
            if not (RUN / (task + ".json")).is_file() or not task.isidentifier() or task == "SCHEDULES":
                raise ValueError(task)
            env["SR_TASK"] = task
            cmd = [PY, "-B", str(RUN / "run.py"), "100"]
        elif action == "run":
            cmd = [PY, "-B", str(RUN / "dispatch.py")]
        else:
            raise ValueError(action)
        subprocess.run(cmd, cwd=RUN, env=env, check=True, pass_fds=(lock.fileno(),))


if __name__ == "__main__":
    main()
