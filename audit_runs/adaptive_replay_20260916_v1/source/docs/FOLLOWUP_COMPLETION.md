# Follow-up audit completion evidence

Completed report: [REPORT.md](/data/code/FastWAM/audit_runs/followup_20260912_v1/analysis/REPORT.md).
Raw run: `/data/ckpt/FastWAM/audits/20260912_followup_v1`.
ACP job `pt-7jsbgqs2` is `SUCCEEDED`; no further GPU job or predictor implementation was started.

## Requirement-by-requirement evidence

| Requirement | Inspected evidence |
|---|---|
| sigma=.75, NFE2/4 matched prior ablation | 258 states × 2 NFE × 3 priors = 1548 saved predictions; independent verification checks actual timesteps, deltas, NFE, sigma, initial noise and mixture tensors |
| Same current observation and noise | Each state replays one saved NPZ, one shared input/proprio/noise mapping; input hashes are checked before/after inference; all 258 fresh full-NFE references reproduce historical outputs with RMSE0 |
| True previous tail | Raw prior tensor equals previous full plan after its 10 executed actions; overlap22 and zero suffix10 checked independently |
| Same-task shuffled tail, not aligned | Exact within-task one-to-one donor permutation, different episode and chunk, equal overlap; every donor tensor checked against its raw source |
| Zero prior | Every element is independently checked as zero; starting state is .75 times the identical Gaussian noise |
| Normal full-NFE reference and primary overlap error | Fresh NFE10 reference per state; overlap/full/arm/gripper errors recomputed from raw tensors in float64; all 2064 matched-plus-cold predictions checked |
| Per-state failures and stale-plan analysis | D_per_state.csv, D_failure_states.csv, D_staleness_summary.csv; report includes actual worst states, group medians, failure rates and weak continuous correlations rather than a causal claim |
| Roughly3–5 tasks per suite, not full benchmark | Exactly task0/1/2 in each of four suites, 12 tasks; task0 reused from pilot, task1/2 selected before collection |
| Small number of successful episodes per task | Exactly3 successes per task; 37 attempts total, including one retained failed libero_10/task1 episode |
| A: prefix4, full-tail, trajectory divergence | 545 consecutive transitions recomputed independently; A_summary.csv and all37 trajectories rendered across12 task panels |
| B: sigma=.75, NFE2/4, equal-NFE cold, win rate | 516 paired state/NFE metrics independently recomputed; B_summary.csv includes task/suite/global means and strict wins |
| C: required-NFE distribution, same tolerances | 295 states × .005/.01/.02/.05 =1180 independent N* checks; full cold1–10 candidates, strict threshold, distributions and trajectories saved |
| Task/suite/global reporting | A/B/C/D summary CSVs each cover12 tasks,4 suites and global aggregate; task-equal and successful-only sensitivity analyses also provided |
| Assess robustness before predictor work | Report explicitly concludes ABC signals mostly persist, but true prior content is not consistently superior to matched zero/shuffled controls; predictor not implemented |

## Integrity and scope

- `verification.json`: 582 baseline plans,545 transitions,295 oracle states,258 matched states,2064 predictions and1180 N* rows passed.
- 20 unit tests passed, including scheduler semantics, control preservation, donor constraints, strict tolerance, paired aggregation and task weighting.
- Frozen inference source and separate frozen analysis source are recorded in `analysis_manifest.json` and `reproduction.json`; all report artifact links and hashes were checked.
- Original action checkpoint SHA256 remains `1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579`; dataset statistics SHA256 remains `30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638`.
- No policy weights were trained, no reduced-NFE intervention controlled the simulator, and no conclusions are claimed about reduced-NFE closed-loop success or real-robot safety.

## Main numerical result

The full report documents all task and suite exceptions. Globally, warm2/4
reduce overlap error versus ordinary cold2/4 by43.6%/38.0%. However, under matched
intervals, true versus zero improves mean error only2.0% at NFE2 and worsens it
19.0% at NFE4. True wins both controls on64.3%/67.8% of states, not consistently.
The matched-prior result does not justify attributing the main warm/cold benefit
to the true previous plan's content.
