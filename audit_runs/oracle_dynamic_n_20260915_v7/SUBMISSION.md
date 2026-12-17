# ACP submission record

## Frozen source

- Base commit: `7faa71108368fbb3b6885649f112af607427a2d4`
- Snapshot: `/data/code/FastWAM/audit_runs/oracle_dynamic_n_20260915_v7/source`
- Content SHA-256: `7a38c301e4213f0cee7001b0ac3d6c601d67eeeb1b74cb145047350377d55db8`

## Exact-path preflight

- First attempt: `pt-ev0fit0t` (`FAILED`)
- Diagnosed cause: audit-only `sum(deltas)` tolerance assumed float32, while the
  released bf16 inference schedule has up to approximately 9.8e-4 accumulated
  representation error. No sampler, action, scheduler, or weight issue was found.
- Corrected attempt: `pt-el7b8psy` (`SUCCEEDED`)
- Output: `/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_preflight_v7`
- Scope: `libero_goal/task0`, one matched fixed/oracle episode
- Verified: H100 80GB, PyTorch 2.7.1+cu128, 12 oracle states, ten proper candidates
  per state, identical initial-noise hashes, timestep 1000 for every candidate,
  selected-prefix equality, raw-metric recomputation drift 6.94e-18, and complete
  analysis artifacts.

## Full run

- Job: `pt-8yi7timo`
- Display name: `fastwam-oracle-dynn-full-0915-v7`
- Profile/workspace: `loop` / `share-space-01e`
- Pool/spec: `computing-cluster-01e-02` / `N6lS.Iu.I10.1` (1×N6lS-80GB)
- Image: `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`
- AFS: `01995896-d54c-7816-90b3-0ce73bce9936`, subdir `/L202500128`, mounted `/data`
- Scheduling: Spot, normal priority, zero retries
- Runtime bound: 43200 seconds
- Output: `/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7`
- Scope: 12 tasks × 3 matched initial states, fixed N=10 then oracle delta=.01
- State at last submission verification: `RUNNING`; live worker reported NVIDIA H100
  80GB HBM3 and PyTorch 2.7.1+cu128, and entered real LIBERO environment stepping.

## Final verification

- ACP describe now reports `SUCCEEDED`, completed `2026-09-14T17:46:06Z`
  (`2026-09-15 01:46:06` Asia/Shanghai), zero retries.
- Both phases completed all 12 tasks and 36 episodes, with empty failed-task lists.
- Fixed N=10: 35/36 success; oracle delta=.01: 35/36 success.
- Independent analysis matches the worker's summary byte-for-byte.
- Completion verifier passed: 550 oracle sweeps, 5,500 candidate chunks,
  1,108 saved observation files with valid hashes, reproducible seed/noise hashes,
  selected-candidate equality, denormalization/gripper conversion and executed-prefix equality.
- Frozen snapshot: all 136 files match their recorded SHA-256 values.
- Tests: `python -m pytest tests -q`, 46 passed.
- Final report: `/data/code/FastWAM/docs/ORACLE_DYNAMIC_N_AUDIT.md`.
