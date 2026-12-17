# Training-free token_dispersion_l29 calibration audit

Status: preparation and primary inventory verified; **GPU score replay pending authorization**.
No actual calibration result, held-out performance claim or closed-loop policy is available yet.

## Frozen experiment choices

- Primary source: the 550 delta=.01 oracle-visited states from
  `/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v7/oracle_delta_001`.
- 36 episodes, 12 tasks, four suites, task IDs 0–2; no mixing with older 295 states.
- Label: first proper N=1..10 with saved raw full-horizon normalized RMSE < .01.
- Score: original `token_dispersion_l29`, post-layer hidden state:
  mean over features of sqrt(mean over action tokens of centered hidden squared).
- Replay: one sigma=1 Action-DiT forward per state. N=1 terminates the sampler
  after that shared forward; its resulting action is discarded. No oracle rerun.
- Original released weights, observation image conversion, prompt, normalized
  proprioception, sigma shift and seed-reconstructed Gaussian noise are reused.
- Each replay checks raw observation/proprio/noise hashes and actual first latent
  after dtype conversion, timestep 1000, and actual_nfe=1; conditioning tensor
  hashes are captured. Original records do not contain per-forward conditioning
  hashes, so they cannot support a historical bitwise-conditioning comparison.
- Primary coverage .90; .80/.95 sensitivity only. Largest acceptable complete
  tied-score prefix, not first acceptable prefix and not the last prefix before
  an initial violation. Thresholds are asserted monotone, never repaired.
- Predeclared minimum accepted calibration support: **10 states**. This is a
  meaningful-prefix guard, not a held-out-selected parameter; expose the setting
  and accepted counts in every table. Disabled N has no accepted region.
- N=10 fallback is +infinity. Predict the smallest inclusive accepted N.
- Per-N prefix under-rate <=.10 does not mathematically guarantee <=.10 for
  the combined smallest-N mapping; save its calibration metrics separately.
- Four-task splits A/B/C use task0/task1/task2 respectively from each suite;
  eight-task folds hold out each one task ID. No random state/episode splits.
- Freeze tables and score-only predictions before held-out label evaluation.
- Calibration-median baseline uses ceil(median(calibration N*)) for integer N;
  include all fixed N=1..10 and oracle lower bound.
- Report each split independently. Compare 4-vs-8 on exactly matching held-out
  state IDs as well as the overall folds; never pool repeated held-out states.
- Under-allocation severity is conditional on under-allocation; also retain
  zero-inclusive average deficit to support per-task stability comparisons.
- Existing ridge is only a historical reference unless matched predictions on
  these 550 states already exist. Never refit or tune against ridge.

## Prepared artifacts

- `audit_runs/token_dispersion_calibration_20260915_v1/primary_inventory.json`:
  all 550 state identities, episode/observation checksums, noise hashes and N*.
- `experiments/libero/extract_oracle_token_dispersion.py`: inventory verification,
  four-suite preflight, first-forward-only GPU extraction, resumeable metadata.
- `experiments/libero/calibrate_token_dispersion.py`: frozen threshold tables,
  all metrics, per-task/task-macro/suite-macro summaries, per-state predictions,
  fixed-N/median/oracle baselines, six frontier plots, matched 4-vs-8 comparison.
- `tests/test_token_dispersion_calibration.py`: tied scores, largest prefix,
  minimum support, exact coverage boundary, monotonicity, inclusive allocation,
  deficits, task splits, and full synthetic artifact generation.

## Execution (completed)

Authorized job `pt-hly4pbdf` succeeded on one observed H100 80GB Spot GPU,
2026-09-15 15:21:34–15:32:37 +08, zero retries. All 550 first-forward scores,
18 tables, six task-level folds and independent metric cross-checks passed.
All six frontier plots were inspected. Final interpretation and artifact links:
`audit_runs/token_dispersion_calibration_20260915_v1/FINAL_REPORT.md`.
Four-task coverage does not generalize reliably; eight-task calibration does
not consistently resolve this. No closed-loop rule was implemented.

### Original execution plan

Proposed resource: one Spot worker with `N6lS.Iu.I10.1`, pool
`computing-cluster-01e-02`, profile `loop`, workspace `share-space-01e`, same
versioned image and AFS mount as the previous audit, zero automatic retries,
finite two-hour bound. Verify actual GPU on worker. Freeze and hash source before
submission. Output is unique to this audit and must not overwrite raw oracle data.

Run four first-forward preflight states, verify their metadata, then extract the
remaining states (resume skips already completed metadata). On CPU, calibrate
the complete states.csv and inspect all six frontier plots. Required final report
answers all seven user questions, including whether larger calibration materially
helps, severity/worst task, fixed-N dominance, and whether closed-loop follow-up
is justified. Do not claim success preservation or implement online execution.
