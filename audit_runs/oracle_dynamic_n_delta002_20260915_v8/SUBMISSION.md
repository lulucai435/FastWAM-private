# Delta=.02 oracle closed-loop submission

- Authorized: same Spot configuration, 12 selected tasks × 3 matched initial states;
  reuse completed fixed-N=10 baseline. No delta=.04 job authorized/submitted yet.
- Job: `pt-9448f8tc`, display `fastwam-oracle-delta002-0915-v8`.
- Profile/workspace: `loop` / `share-space-01e`.
- Pool/spec: `computing-cluster-01e-02` / `N6lS.Iu.I10.1`, one worker, one GPU.
- Scheduling: Spot, NORMAL, no automatic retries; finite 43200-second timeout.
- Image: `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`.
- AFS: `01995896-d54c-7816-90b3-0ce73bce9936`, `/L202500128` mounted at `/data`.
- Output: `/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_delta002_v8`.
- Reused baseline: `/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/fixed_n10`.
- Frozen source: `/data/code/FastWAM/audit_runs/oracle_dynamic_n_delta002_20260915_v8/source`.
- Base commit: `7faa71108368fbb3b6885649f112af607427a2d4`.
- Source content SHA256: `7fa5c40b96951e55f56b5b8e06d081326feea3225442f900147872c7a88b2e27` (138 files verified).
- Relative to v7 frozen source, only existing analyzer and run script changed;
  every `src/` file and `eval_libero_single.py` hash is identical. Changed files
  allow configurable delta/baseline root and label the report using actual delta.
- Prior GPU preflight/full run covers this unchanged inference path. Current
  focused static/synthetic tests: 6 passed; shell syntax check passed.
- Created 2026-09-15 12:47:37 Asia/Shanghai. Describe confirmed `STARTING`, correct
  ownership, source command, delta=.02, baseline path, Spot, mount, image and spec.

## Exact worker command

```bash
timeout 43200 env \
  FASTWAM_PROJECT_ROOT=/data/code/FastWAM/audit_runs/oracle_dynamic_n_delta002_20260915_v8/source \
  FASTWAM_RUNTIME_ROOT=/data/code/FastWAM \
  FASTWAM_SOURCE_COMMIT=7faa71108368fbb3b6885649f112af607427a2d4 \
  FASTWAM_ORACLE_OUTPUT=/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_delta002_v8 \
  FASTWAM_BASELINE_ROOT=/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/fixed_n10 \
  FASTWAM_ORACLE_DELTA=0.02 FASTWAM_NUM_GPUS=1 FASTWAM_NUM_TRIALS=3 \
  FASTWAM_ORACLE_PHASE=oracle-analysis \
  bash /data/code/FastWAM/audit_runs/oracle_dynamic_n_delta002_20260915_v8/source/scripts/run_oracle_dynamic_n_audit.sh
```

Final results remain unproven until job termination, 36 complete matched oracle
episodes, independent raw-error/decision/execution verification, and comparison
with fixed N=10 and delta=.01. Alternative labels remain offline-only.

## Live worker verification

- State `RUNNING`, started `2026-09-15T04:50:00Z` (12:50 Asia/Shanghai).
- Actual hardware: NVIDIA H100 80GB HBM3, 81559 MiB; PyTorch 2.7.1+cu128.
- CUDA initialization passed. All 47 unit tests passed after delta generalization.
- Released checkpoint and matching dataset stats loaded successfully; first
  LIBERO episode entered environment stepping. Failed-task queue remains empty.
