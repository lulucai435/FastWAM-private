# Follow-up feasibility audit protocol

This follow-up implements the user's matched-interval prior ablation and a
preselected expansion from task0 to task0/1/2 in all four LIBERO suites. It does
not implement a Video-DiT predictor or change the pretrained weights.

Completed results: [report](/data/code/FastWAM/audit_runs/followup_20260912_v1/analysis/REPORT.md)
and [completion evidence](FOLLOWUP_COMPLETION.md).

## Collection

- Reuse task0 pilot data at `/data/ckpt/FastWAM/audits/20260912_034314/audit`.
- Collect task1 and task2 in `libero_10`, `libero_goal`, `libero_object`, and
  `libero_spatial`; target three successful episodes each, at most six attempts
  each. Keep every failed attempt. There is no task-selection based on outcomes.
- All real control actions remain the ordinary full-NFE=10 cold prediction.
- H=32, D=7, execution prefix=10, overlap=22, original sigma_shift=5, seed=42.
- Save every baseline replan and observation; oracle grid is the first eight
  replans of each episode, cold NFE1–10 and warm sigma=.75/1 with NFE2/4.
- Only successful-episode sensitivity results filter failures; the default
  report includes every collected episode.

## Matched-interval replay

After collecting all episodes, replay every oracle state with an aligned previous
tail. The three priors are true tail, shuffled tail, and zero. All use exactly
the same saved current observation, proprio, Gaussian noise, sigma=.75 to zero,
NFE2 or4, shifted timestep schedule, dtype, and checkpoint. Newly exposed suffix
positions are zero in normalized action space for both tail conditions.

The shuffled condition is a deterministic within-task one-to-one permutation of
the evaluated prior pool, preserving its marginal distribution exactly. Donors
must have a different episode and a different control-chunk index, and identical
overlap length. A constrained bipartite matching seeded42 implements this rule;
no error or output is used to choose a donor. Donor IDs and tensors are saved.

The same saved observation is freshly evaluated with the ordinary NFE10 reference
and cold NFE2/4. Two pilot states from distinct suites must pass GPU replay
preflight before collecting new tasks. Full-NFE reference drift above .001
aborts, and every observed drift is recorded rather than hidden. Matched-prior
call order is deterministically rotated by state to reduce call-order confounds.
Input hashes, actual initial flow states, actual timesteps/deltas, and output
tensors are saved and checked. No intervention is executed in the simulator.

## Metrics and interpretation

- A: prefix4 and full-tail overlap RMSE on every consecutive baseline replan;
  trajectories include all episodes, not just representatives.
- B: sigma=.75 true-tail warm versus sigma=1 cold at equal NFE2/4, paired on the
  identical eligible states; overlap RMSE and strict win rate.
- C: minimum cold NFE with full-horizon RMSE strictly below .005/.01/.02/.05,
  identical to pilot definitions. NFE10 shares the stored full-NFE reference.
- Matched: overlap RMSE is primary; full-horizon, arm-only, and gripper MAE are
  secondary. Report true versus shuffled, true versus zero, and their joint
  strict win rate, plus zero versus cold to isolate shortened-interval benefit.
- Report per-state, per-task, per-suite and global results. Add task-equal means
  and a paired task-cluster bootstrap (10000 draws, seed20260912) to avoid treating
  correlated replans as independent samples.
- Staleness is the hindsight overlap RMSE between the true prior and current
  reference. Relate it to prior-advantage failure via medians, within-scope upper
  quartile failure rates, and Spearman correlation. This is not a deployed stale
  classifier or a ground-truth semantic staleness label.

## Reproducibility

Submission: `pt-7jsbgqs2`, profile `loop`, workspace `share-space-01e`, pool
`computing-cluster-01e-02`, one `N6lS.Iu.I10.1` Spot worker, finite two-hour cap.
Actual GPU: H10080GB; torch2.7.1+cu128. Image:
`registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`.
AFS volume `01995896-d54c-7816-90b3-0ce73bce9936`, own subdir `/L202500128`, mount `/data`.

Inference source is pinned at
`/data/code/FastWAM/audit_runs/followup_20260912_v1/source`, base commit
`7faa71108368fbb3b6885649f112af607427a2d4`, 106 manifest-verified files with content
SHA256 `4e6edc5811b753f580c0e730b36cb45366555c329d943a1c84f5f587255ee0fd`.
Postprocessing scripts are separate from this frozen inference snapshot and are
recorded in the analysis manifest on completion.

Raw output: `/data/ckpt/FastWAM/audits/20260912_followup_v1`.
Main entry points: `followup_refinement_audit.py`,
`analyze_followup_refinement_audit.py`, `verify_followup_refinement_audit.py` in
`experiments/libero/`, with launcher `scripts/run_followup_refinement_audit.sh`.

The cluster skill influenced the named-profile/read-only preflight, exact-target
authorization, immutable AFS snapshot, hardware and environment verification,
bounded GPU job, and durable per-episode/per-state outputs.
