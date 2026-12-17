# Pre-Action difficulty audit — complete

Full user objective completed, including all 30 current Video-DiT V layers,
not just the archived l19 stage. Final English report: RESULTS.md.
Final verdict record: FINAL_SUMMARY.json. Completion evidence: REVIEW_COMPLETE.json
and COMPLETION_CHECKLIST.md. Historical Stage1 results remain unchanged.

Reused 772 states / 28 tasks / 4 suites, frozen s and delta=.01 prior-guided N*.
Six statistic families × 30 layers = 180 primary candidates; two old-tail controls
remain separate. Archived l19 tensors were reused. The remaining layers were
extracted in authorized job pt-z6sigu7w, SUCCEEDED on H100 80GB, torch2.7.1+cu128,
2026-09-27 20:20:16–20:33:35 +08. No retries or follow-on GPU jobs.

Runtime: 3 warmup + 772 measured Video prefills, zero Action-DiT NFE, zero forbidden
action attempts, zero environment steps. The opt-in return precedes action schedule
construction and hard guards prohibit Action-DiT entrypoints. No final allocator,
environment replay or closed-loop deployment. Both /data and /share mounts verified.

Independent review verified all raw hashes, all 772×30×6 feature values using direct
pairwise/eigenvalue formulas, controls, all fixed OOF predictions, every inner score
in all 28 outer folds with augmented least squares, all correlations, metrics,
bin diagnostics and CSV tables. All 21 CPU tests passed. No zero-token or zero-energy
layer-states occurred. Fresh l19 drift (relative-L2 0.00719–0.00905) is documented;
archived l19/s/N* are not replaced. Observation latents matched; measured new graphs=0.

Final verdict: WEAK / NO (no robust incremental benefit demonstrated by the nested
task-held-out layer/feature search). Strongest retrospectively fixed candidate is
l28/V token dispersion: pooled rho .340811, demeaned .212312, positive 21/28 tasks.
Fixed s+c macro-MAE 1.302947 looks favorable, but nested selection produces 1.376110
versus 1.352797 for s-only: 1.72% worse, 13 tasks improve / 15 worsen. Task-mean
residual spread improves in only 1/5 s bins. Selected candidates vary across folds.
The old-tail first-variation control gives 1.301882, a modest 3.76% fixed-feature
gain, but is not evidence of an intrinsic current-state difficulty signal.

Raw durable output: /data/ckpt/FastWAM/audits/20260927_preaction_layers_v1.
Full tables, OOF predictions and folds: all_layers/analysis_v1.
No required work remains for this audit; further feature searches or deployment
would be a new experiment, not implied by this completion.
