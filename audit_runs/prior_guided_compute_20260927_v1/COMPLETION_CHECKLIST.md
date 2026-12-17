# Completion audit — measured sweep and scientific review complete

This checklist preserves the full user objective. Completion is based on the
measured 772-state GPU sweep, reread raw arrays/traces and final scientific report,
not on CPU preparation alone. All paths are relative to this audit directory;
raw output is `/data/ckpt/FastWAM/audits/20260927_prior_guided_compute_v1`.

| Requirement | Authoritative evidence inspected | Status |
|---|---|---|
| Fixed l19/V/relative-L2, no reselection | Frozen INPUTS and original scores; all772 means/four-seed values rechecked by scientific_review.py | Complete |
| H32/E16/N10, same checkpoint/preprocessing/seed | Frozen source/config manifest, original856 plan hashes, runtime checkpoint/stats hashes and all first-input/noise traces | Complete |
| Prior only in first16; unscaled epsilon last16 | All772 saved float32 initializations and BF16 first-network inputs checked against the masked formula for every N | Complete |
| Separate N-step candidates, fresh N10 | Frozen infer_action/sweep implementation, all7,720 observed call traces, pure-noise N10 initializations | Complete |
| Explicit schedule | User authorization, frozen RUN_PLAN shift5, actual N-dependent timesteps/deltas and ideal nodes | Complete |
| All N1..10 error curves | Raw arrays, verified_analysis_v1/error_curves.csv, independent direct RMSE checks, RESULTS.md aggregate table | Complete |
| Conservative oracle at all four deltas | All3,088 labels rechecked by separate backward suffix scan, no first-hit substitution | Complete |
| Distribution, mean/median, NFE bound, pooled/demeaned rho | Independently recomputed global statistics; verified_analysis_v1/SUMMARY.json and report table checks | Complete |
| Signal bins, task signs, same-range task dependence | All task/bin cells and correlations rechecked; per_task.csv, task_bins.csv and RESULTS.md with small-cell caveat | Complete |
| Non-monotonic frequency/severity | Recomputed adjacent rises; raw numerical review, SUMMARY.json and report frequencies/jump sizes | Complete |
| No classifier, adaptive policy or environment rerun | Frozen offline collector, runtime environment_steps=training_steps=0, one authorized job | Complete |
| Short English report and PROMISING/PARTIAL/WEAK verdict | RESULTS.md: PARTIAL, useful ranking association but task dependence/no allocator or closed-loop validation | Complete |

`JOB_COMPLETE.json`: pt-6s9idvd9 SUCCEEDED, zero retries, 17m01s.
`verified_analysis_v1/NUMERICAL_REVIEW.json`: all raw bundles/source/inputs reread.
`INDEPENDENT_REVIEW.json`: separate error/label/rank/task/bin/CSV implementation agrees.
`REVIEW_COMPLETE.json`: final report table/link checks and evidence hashes.
Automatic `RESULTS_DRAFT.md` and its pending-verdict flag are retained as historical
intermediate artifacts; `RESULTS.md` and the final review marker supersede them.
