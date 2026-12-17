#!/usr/bin/env python3
"""Rebuild the small, auditable transfer staging tree from frozen run sources."""
from pathlib import Path
import hashlib, json, shutil, tarfile, tempfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
STAGE = OUT / "staging"

def copy_file(src, rel):
    dst = STAGE / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

def copy_dir(src, rel):
    dst = STAGE / rel
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))

if STAGE.exists(): shutil.rmtree(STAGE)
STAGE.mkdir()
p = Path("audit_runs/world_action_value_probe_20261108_v2")
for f in ["worker.sh","test_probe_runtime.py","submit.py","seal.py","run_experiment.py","probe_runtime.py","prepare.py","COHORT.json","LOCAL_TESTS_RUNTIME.json","LOCAL_VALIDATION.json","MANIFEST.json","MODEL_IDENTITY.json","PROTOCOL.json","REVIEW.json","SCHEDULES.json","SOURCE_PINS.json","V1_FAILURE_RECEIPT.json","plan.json"]:
    copy_file(ROOT/p/f, p/f)
for f in sorted((ROOT/p/"inputs").glob("*.npz")): copy_file(f, p/"inputs"/f.name)
q = Path("audit_runs/world_action_value_pipeline_20261107_v1")
for f in sorted((ROOT/q).iterdir()):
    if f.is_file(): copy_file(f, q/f.name)
a = Path("audit_runs/action_residual_acs_20261019_v1")
for f in ["BASE_EXECUTION_MANIFEST.json","INPUTS.json","README.md","SPLITS.json","STATE.md","analyze.py","benchmark.py","diagnostics.py","legacy_runtime.py","model_io.py","prepare.py","protocol.py","run_audit.py","runtime.py","skip_schedule.json","experiment_manifest.json","source_manifest.json","submission_plan.json","worker.sh","worker_unique.sh","submit.sh"]:
    if (ROOT/a/f).is_file(): copy_file(ROOT/a/f, a/f)
copy_dir(ROOT/a/"source", a/"source")
for f in ["online_runtime.py"]: copy_file(ROOT/"audit_runs/global_dynamic_cache_20261025_v1"/f, Path("audit_runs/global_dynamic_cache_20261025_v1")/f)
copy_file(ROOT/"audit_runs/dynamic_budget_value_20261103_v1/runtime_features.py", "audit_runs/dynamic_budget_value_20261103_v1/runtime_features.py")
copy_file(ROOT/"audit_runs/world_read_diagnostic_20261020_v1/attention_probe.py", "audit_runs/world_read_diagnostic_20261020_v1/attention_probe.py")
for f in ["COHORT.json","SCHEDULES.json"]: copy_file(ROOT/"audit_runs/world_action_model_20261107_v1"/f, Path("audit_runs/world_action_model_20261107_v1")/f)
for f in ["run_local.sh","check_env.py","upload_aoss.py"]: copy_file(OUT/f, Path("audit_runs/world_action_value_transfer_20261108_v2")/f)
# Close the frozen probe's sealed file manifest mechanically. This
# includes its small stats asset and resource inventory; verify original hashes.
probe_manifest=json.loads((ROOT/"audit_runs/world_action_value_probe_20261108_v2/MANIFEST.json").read_text())
for abs_path, expected in probe_manifest["files"].items():
    rel=Path(abs_path.removeprefix("/data/code/FastWAM/"))
    src=ROOT/rel
    if not src.is_file(): raise SystemExit(f"manifest source missing: {src}")
    data=src.read_bytes()
    actual=hashlib.sha256(data).hexdigest()
    if actual != expected: raise SystemExit(f"manifest hash mismatch before copy: {rel}")
    copy_file(src, rel)
    if hashlib.sha256((STAGE/rel).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"manifest hash mismatch after copy: {rel}")
manifest_verified_count=len(probe_manifest["files"])
# Small (1.41 MiB) prototype is bundled as an optional reference for follow-on
# ACS analysis; the smoke inference path does not consume it.
prototype=ROOT/"audit_runs/ab_video_kv_pruning_robotwin_20261010_v1/results_v1/calibration_query_prototypes.pt"
prototype_sha=hashlib.sha256(prototype.read_bytes()).hexdigest()
if prototype_sha != probe_manifest["model_identity"]["assets"]["prototype_sha"]:
    raise SystemExit("prototype SHA mismatch")
copy_file(prototype, Path("audit_runs/ab_video_kv_pruning_robotwin_20261010_v1/results_v1/calibration_query_prototypes.pt"))
# Curated dynamic-budget development material; intentionally only the small
# development/test datasets and source/protocol, not its complete history.
d=Path("audit_runs/dynamic_budget_value_20261103_v1")
for name in ["runtime_features.py","budget_selectors.py","experiment_io.py","collect.py","evaluate.py","pipeline.py","prepare.py","prepare_inputs.py","prepare_schedules.py","seal.py","test_runtime_features.py","test_selectors.py","PROTOCOL.json","SCHEDULES.json"]:
    copy_file(ROOT/d/name, d/name)
for split in ["development_dataset","test_dataset"]:
    for name in ["DATASET.json","DATASET.npz"]: copy_file(ROOT/d/split/name, d/split/name)
for src in ["audit_runs/alternative_directions_20261031_v1/REPORT_ZH.md",
            "audit_runs/control_value_budget_20261029_v1/REPORT_ZH.md",
            "audit_runs/cache_repair_rollout_20261030_v2/results/REPORT_ZH.md"]:
    source=ROOT/src
    copy_file(source, Path(src))
# Current FastWAM development tree for continued ACS/dynamic-budget work. Exclude
# interpreter caches and generated/large data; retain source, configs, tests, docs.
for name in ["src","configs","scripts","experiments","tests","docs"]:
    copy_dir(ROOT/name, name)
for name in ["README.md","README_zh.md","pyproject.toml","LICENSE"]:
    if (ROOT/name).is_file(): copy_file(ROOT/name, name)
# Deliberately leave all paths and bytes in frozen manifests untouched.
records=[]
for f in sorted(x for x in STAGE.rglob("*") if x.is_file()):
    b=f.read_bytes()
    records.append({"path":f.relative_to(STAGE).as_posix(),"size":len(b),"sha256":hashlib.sha256(b).hexdigest()})
for name in ["UPDATED_README_ZH.md","EXTERNAL_ASSETS.json","PREPARATION_ENVIRONMENT.json","WORKER_DEPENDENCIES.json"]:
    b=(OUT/name).read_bytes()
    records.append({"path":"../"+name,"size":len(b),"sha256":hashlib.sha256(b).hexdigest()})
(OUT/"PACKAGE_CONTENTS.json").write_text(json.dumps({"format":"FastWAM-world-action-value-transfer-v2","files":records},indent=2)+"\n")
tar=OUT/"FastWAM_world_action_value_transfer_20261108_v2.tar.gz"
if tar.exists(): tar.unlink()
with tarfile.open(tar,"w:gz",compresslevel=6) as tf:
    tf.add(STAGE,arcname="FastWAM_world_action_value_transfer_20261108_v2/staging")
    for name in ["UPDATED_README_ZH.md","EXTERNAL_ASSETS.json","PREPARATION_ENVIRONMENT.json","WORKER_DEPENDENCIES.json","PACKAGE_CONTENTS.json"]:
        tf.add(OUT/name,arcname=f"FastWAM_world_action_value_transfer_20261108_v2/{name}")
# Verify the actual archive before recording local build evidence. The check file
# stays alongside the tar (its own archive digest cannot be embedded in that tar).
with tempfile.TemporaryDirectory() as td:
    with tarfile.open(tar,"r:gz") as tf: tf.extractall(td)
    base=Path(td)/"FastWAM_world_action_value_transfer_20261108_v2"
    for rec in records:
        target=(base/"staging"/rec["path"]) if not rec["path"].startswith("../") else base/rec["path"][3:]
        data=target.read_bytes()
        if len(data)!=rec["size"] or hashlib.sha256(data).hexdigest()!=rec["sha256"]:
            raise SystemExit(f"archive verification failed: {rec['path']}")
h=hashlib.sha256(tar.read_bytes()).hexdigest()
(OUT/"LOCAL_PACKAGE_CHECK.json").write_text(json.dumps({"result":"PASS","archive":tar.name,"archive_size":tar.stat().st_size,"archive_sha256":h,"file_count":len(records),"stage_file_count":sum(not x['path'].startswith('../') for x in records),"probe_manifest_entries":manifest_verified_count,"probe_manifest_verified":"full sealed v2 manifest source and staging SHA-256 exact","verified":"tar extraction and per-file size/SHA256 match"},indent=2)+"\n")
print(f"files={len(records)} stage_bytes={sum(r['size'] for r in records if not r['path'].startswith('../'))} tar_bytes={tar.stat().st_size} archive_sha256={h} tar={tar}")
