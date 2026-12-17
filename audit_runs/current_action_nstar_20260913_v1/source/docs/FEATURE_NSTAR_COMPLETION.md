# Fast-WAM feature-to-N* completion audit

## Outcome

The primary delta=.01 hypothesis is directionally supported but not confirmed. The strongest of 30 predeclared Video-DiT drift signals is layer-22 mean-pooled V relative L2: global Spearman rho=.171 (uncorrected p=.00586, BH FDR q=.146), task-adjusted rho=.114, cheap-baseline-adjusted descriptive rho=.137, and task-macro rho=.181 with task bootstrap interval [.071,.298]. Eight of 12 within-task correlations are positive. The strongest cheap baseline is pixel MAE at rho=.054.

The same Video-DiT signal weakens to rho=.077 at delta=.005 and rho=.059 at delta=.02. Accordingly, this is an exploratory representation signal, not sufficient evidence to train or deploy an NFE selector.

## Requirement audit

| Requirement | Evidence | Status |
|---|---|---|
| Reuse the existing 12-task Experiment-C audit | Exactly 295 existing states from 37 episodes, 12 tasks and four suites are matched to the unchanged label CSV | Satisfied |
| Keep primary N* at delta=.01; .005/.02 only sensitivity | Metadata copies only these three existing labels; label SHA256 is recorded; oracle payloads are never recomputed | Satisfied |
| Inspect several representative Video-DiT layers | Structural quintiles 0, 7, 14, 22 and 29 of the actual 30-layer implementation were fixed before extraction | Satisfied |
| Compact already-computed representations | For each layer, only 3072-D token means of post-block hidden, K and V are saved; no full token tensor is persisted | Satisfied |
| Consecutive cosine and relative-L2 drift | Both metrics are present for all 30 layer/representation combinations on all 258 states with predecessors | Satisfied |
| Proprio, gripper and cheap visual baselines | Nine unlearned signals cover normalized/raw state, scalar/binary gripper and raw-pixel differences; no new vision model is used | Satisfied |
| Compare Video-DiT against simple baselines | Global, task-adjusted, baseline-adjusted, per-task, per-suite, task-macro bootstrap, AUROC and BH-FDR results are saved | Satisfied |
| Preserve policy behavior | Feature extraction is opt-in; default API remains `None`; all 295 feature-returning NFE10 replays match saved normal NFE10 actions with RMSE=0 | Satisfied |
| Do not train a selector or implement adaptive NFE | No weights are updated, no selector exists, no environment is created or stepped, and no adaptive path is added | Satisfied |

## Integrity and reproducibility

ACP job `pt-xza3z47w` succeeded on one H100 80GB Spot worker. The job used the immutable GPU source snapshot under `audit_runs/feature_nstar_20260913_v3/source`; analysis used the separately frozen `analysis_source`. Exact resources, hashes and incident provenance are in `audit_runs/feature_nstar_20260913_v3/reproduction.json`.

Independent verification checks all 295 feature/metadata pairs, input and feature hashes, 13,593,600 pooled values, 10,836 saved drift/label values, and 117 global correlations. The artifact manifest covers 606 files. The final related regression suite reports 29 passed tests.

The first two feature attempts failed before extraction because ACP assigned GPUs with effectively no free memory. A dedicated diagnostic saw a clean 80GB device, while the captured v2 bootstrap showed 81,013 MiB already occupied and only 67 MiB free with no process visible inside the container. The successful v3 added a 60,000 MiB startup-free-memory gate and began with 81,080 MiB free. Failed attempts produced no feature states and remain documented rather than silently discarded.

## Artifacts

- Primary report: `audit_runs/feature_nstar_20260913_v3/analysis/REPORT.md`
- Machine summary: `audit_runs/feature_nstar_20260913_v3/analysis/summary.json`
- Complete state and aggregate tables: `per_state_drift.csv`, `global_signal_summary.csv`, `per_task_signal_summary.csv`, `per_suite_signal_summary.csv`
- Independent verification: `verification.json`
- Checksums: `artifact_manifest.json`
- Raw compact features: `/data/ckpt/FastWAM/audits/20260913_feature_nstar_v3`

No predictor-training or adaptive-NFE follow-up job was submitted.
