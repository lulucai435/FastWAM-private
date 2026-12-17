# Completion audit

## Scope and immutable inputs

| Requirement | Evidence | Status |
|---|---|---|
| Reuse exactly 295 Experiment-C states across 12 LIBERO tasks | Independent verifier: 295 states, 12 tasks, 37 episodes; task sizes 10×24, 1×23, 1×32 | Proven |
| Primary `delta=.01`; sensitivity `.005/.02` | `scalar_sensitivity.csv` contains 24×3=72 score/tolerance rows | Proven |
| Labels unchanged | Label CSV SHA-256 `ed35b4b406fc84febdb5f3013252e4849ef349626299d5c988f44f5bd6f4b49d`; verifier matched every state and tolerance | Proven |
| Same saved Gaussian noise and conditioning | Each metadata record links and hashes the saved observation and noise; verifier checks noise hash equality | Proven |
| First Action-DiT input at `sigma=1`, `x=epsilon` | All 295 metadata records have timestep 1000, sigma 1, and initial-noise hash equal to the input-noise hash | Proven |
| Normal NFE10 replay, no extra Action-DiT call | All records report requested/actual NFE 10, one captured existing first call, and zero extra calls; max replay RMSE 0 | Proven |
| No oracle rerun or adaptive sampling | Raw marker and verifier both record `oracle_rerun=false`, `adaptive_sampler=false` | Proven |
| Fast-WAM model/scheduler unchanged | Start/end SHA-256: `fastwam.py` `76f427…c4cd`, `mot.py` `7c4c90…7643`, scheduler `73d4fe…491d`; verifier passed | Proven |

## Feature and analysis requirements

| Requirement | Evidence | Status |
|---|---|---|
| Recover first clean action using actual flow convention | `scheduler.step(v, delta=-sigma, x_sigma)` verified against `training_target=noise-clean`; independent verifier checks `clean=noise-velocity` at sigma 1 | Proven |
| Fixed, small predeclared candidate set | Exactly 24 candidates: 5 velocity, 7 clean-action, 10 hidden, 2 depth-change | Proven |
| Hidden layers 0/7/14/22/29 | Raw schema contains pooled mean, RMS, and token dispersion for exactly these five layers | Proven |
| No learned scalar predictor/projection/combination | Analysis summary and verifier: predictor fit false, no score combination, no threshold tuning | Proven |
| Signed global/task-macro/per-task Spearman and task bootstrap | Ranking, sensitivity, and 60-row primary per-task table present; 10,000 task-bootstrap draws per score/tolerance | Proven |
| Easy/medium/hard distributions and AUROC | 15 bin rows for top five; AUROC table has 48 rows for thresholds 6 and 8 | Proven |
| Suite stability | 20 suite rows for top five scores across four suites | Proven |
| Required figures | Scatter/trend, difficulty-bin, and tolerance-sensitivity PNGs visually inspected | Proven |
| Compare frozen ridge reference only | Report uses rho `0.6764183664604967`; no ridge refit | Proven |

## Independent verification

- Passed: `true`
- Scalar values independently recomputed: 7,080
- Global score/tolerance correlations independently recomputed: 72
- Raw replay and prior pooled maximum RMSE: 0.0 / 0.0
- Feature artifacts store no full hidden tokens
- All 295 image/proprio/noise input-hash triples match the previous first-Action audit exactly
- Artifact manifest: 609 files, content SHA-256 `465d02bdb1d8b2a7f28f18d7662f587bb7f4d1e3c54f4e2d41135dc4a39f01c4`
- Relevant tests: 27 passed
- Frozen extraction source SHA-256: `f89dfc9a67e8195cfc3ab117663c546bd7beb2ebe23c4fe825bd8adcc87289b1`
- Frozen final analysis/verifier source SHA-256: `451c5b2d33ce1600b380a679f6f61b2f3dac33489754a0e9536e5a7625413995`

## Result

The strongest score is `token_dispersion_l29`: global rho 0.618316, task-macro rho 0.552818, 11/12 tasks with the global positive direction, task-bootstrap 95% CI [0.394483, 0.686114], and aligned AUROC 0.743505 for N*>=8. It remains positive at all tolerances: rho 0.544876 (`.005`), 0.618316 (`.01`), and 0.431351 (`.02`). All four suites are positive (rho 0.321–0.794). This meets the predeclared strong/stable interpretation and justifies a separate training-free N-rule study; no rule is fit here.

## Execution trail

- v1 rejected: eager/compiled mismatch, replay RMSE 0.0017527409
- v2 rejected: incorrect interpretation of pooled feature shape
- v3 rejected: in-graph reductions changed replay, RMSE 0.001907026
- v4 rejected after replay and pooled gates passed: cross-device bitwise self-check differed by at most 1.19e-7
- v5 accepted: job `pt-q2gbwvhv`, 295/295 complete, ACP state `SUCCEEDED`

No rejected version contributed feature values to the final analysis.
