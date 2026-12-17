# Current-feature to N* audit completion

The authoritative report is `audit_runs/current_action_nstar_20260913_v1/analysis/REPORT.md`; machine-readable results are in `summary.json` and the independent checks are in `verification.json` beside it.

## Requirement evidence

| Requirement | Status | Authoritative evidence |
|---|---|---|
| Reuse exactly 295 Experiment-C states and unchanged `delta=.01` labels | Proven | Independent verifier matches all 295 prediction targets and all 295 Action metadata label maps to the existing `C_per_state.csv` (SHA256 `ed35b4...f49d`). |
| No NFE oracle rerun | Proven | Extractor only loads saved episodes/observations/labels; raw marker says ordinary NFE10 replay with no environment; verifier checks `no_oracle_rerun`. |
| Current absolute Video-DiT, not drift | Proven | Analyzer loads each saved current-state pooled tensor directly and selects `(L14,V)`, `(L22,V)`, `(L29,post-hidden)`; no previous-state tensor or subtraction enters any probe. |
| First Action-DiT at sigma=1 with identical conditioning/noise | Proven | 295 metadata files report timestep 1000, sigma 1, original observation hashes and baseline initial-noise hashes. Full NFE10 replay max RMSE is `0.0`. |
| Compact several-layer Action feature, no full tokens | Proven | Each NPZ contains only five `(1024,)` post-hidden token means and `(4,7)` velocity summaries, plus proprio; no token tensor is stored. |
| Lightweight probes and requested controls | Proven | Deterministic ridge probes cover Video, Action, proprio, Video+Action, fixed train median and fixed N=10. No MLP or large model was trained. |
| Task-only split without state/episode leakage | Proven | 12 leave-one-`(suite,task)`-out folds; standardization and 3-fold alpha CV use only the 11 outer training tasks. Independent verifier checks each of 4,425 predictions belongs to its held-out task and all 180 fold rows have exact train/test counts. |
| Minimum ordinal and coarse metrics | Proven | Aggregate and per-task CSVs contain exact accuracy, integer-N MAE, continuous Spearman, under/over rates, easy/medium/hard accuracy and macro-F1. |
| Compare transfer to unseen tasks | Proven | Every prediction is out-of-task. Paired task bootstrap and win/tie/loss counts compare Video, Action, proprio and fixed controls. |
| Answer Q1-Q4 | Proven | `REPORT.md` and `summary.json.conclusions` give explicit answers and caveats. |
| Do not implement adaptive sampling | Proven | Feature capture is opt-in; default policy API remains unchanged. Code tests prove plain and feature-returning Action forwards produce identical tokens. No selector or sampling branch was added. |

## Runtime and verification gates

- ACP job `pt-cim5pn1e`: `SUCCEEDED`, one H100 80GB Spot worker, 2026-09-13 10:24:34Z–10:30:17Z.
- CUDA gate: PyTorch 2.7.1+cu128 recognized the H100 after applying the required driver-library ordering; startup saw 81,080 MiB free.
- Two-suite preflight: both replay RMSE values were `0.0`, correct `(5,1024)` layers and sigma 1.
- Full raw coverage: 295/295 Action feature files, maximum replay RMSE `0.0`.
- Independent verification: 295 states, 37 episodes, 12 tasks, 15 feature variants, 4,425 predictions and 180 fold metrics checked; passed.
- Tests: 15 passed; syntax and diff-whitespace checks passed.
- Plots: main aggregate metrics and per-task MAE were visually inspected after generation.

