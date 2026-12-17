# FastWAM whole-block residual audit and ACS

This isolated audit implements the approved **residual error audit + offline ACS** plan.
It adapts BAC's anchored residual-similarity scheduling to complete action blocks;
it does not implement BAC's BUA, submodule caching, training, or closed-loop evaluation.
Production inference code and the previous block-skipping audit remain unchanged.

## Frozen protocol

- Original BF16 checkpoint/source, action horizon 32, 10 denoising steps, sigma shift 5,
  30 action layers. `source_manifest.json` pins all 82 source/configuration files.
- Reuse 108 historical frozen inputs: 12 tasks × 3 episodes × 3 temporal positions.
  Episode rank 0 is calibration (36); rank 1 validation (36); rank 2 final test (36).
  Episodes are disjoint. These are historical inputs, not previously unseen data.
  Early/middle/late are trajectory positions, not contact/grasp phase annotations.
- Collect each Full block's input/output/residual in BF16. Compute cosine,
  target-normalized L1/L2 error, absolute error and norm ratios on CPU in FP32.
  Denominator floor is 1e-8; both low-norm vectors have cosine 1, only one has 0.
- Fit schedules using calibration only, then seal their hashes before validation.
  Exact per-layer DP maximizes the sum of similarities to each segment's initial
  residual. Ties choose the lexicographically earliest update sequence.
  Preserve Fixed's per-layer update counts; step 0 always executes all blocks.
  Repair any completely skipped step with the minimum-loss same-layer update swap,
  without making its donor step empty. Record all repairs and score losses.
- Four families: Fixed, Global ACS (36 calibration states), Task ACS (3/task),
  Single-state ACS (early state/task). Evaluate all four at 25/50/75% nominal
  skip of the 270 eligible calls. Actual skipped calls are 68/135/203 out of 300.
  Residual tensors reset on every action-chunk inference; only schedules transfer.
- Validation diagnostic outputs: 432 action comparisons, 14-dimensional errors,
  per-task/per-phase summaries, residual profiles and whole-block error propagation.
  Task/Single and 75% are diagnostic comparisons, not deployment candidates.

## Timing and selection

Fresh GPU processes, separate from feature collection, measure these six methods
on all 36 validation states: Eager Full, Compile+Graph Full, and Compile+Graph
Fixed/Global at 25/50%. Each has 3 warmups/state, 5 wall repeats and 2 separate
coarse action-loop repeats. Wall includes original upstream inference and CPU
action return. Action timing includes the scheduler and all Graph live-input copies.
Compilation, capture setup and memory are reported separately.

All comparisons in a split use the same GPU allocation. Every compiled state is
checked against same-schedule Eager; fresh-noise/fresh-observation probes check Graph
input refresh. Execution tolerance is max absolute error <=0.25 and RMSE <=0.02;
this is not a cached-vs-Full quality threshold. Timed repeats must exactly equal
their own warmup outputs; compiler counters must stay unchanged during timing.

Global 25/50 candidates must simultaneously satisfy:

1. Mean state action RMSE <=70% of same-budget Fixed.
2. P90 state RMSE <=same-budget Fixed.
3. Wall mean <=90% of same-allocation Compile+Graph Full.

Choose lowest wall, then lowest RMSE, then lower budget. Freeze this decision before
opening test features. On test, run only Eager Full, Compile+Graph Full, and
Compile+Graph Fixed/Global at the selected budget. Apply the same gates without
retuning. No eligible validation candidate is a completed negative finding and
leaves final test inference unopened. Input integrity hashes may be read earlier.
Action deviation is a quality proxy; no success-rate or broad generalization claim.

## Execution and recovery

`prepare.py` seals code and validates the 108 input hashes. CPU validation:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s . -p 'test_*.py' -v
python prepare.py
bash -n worker.sh submit.sh
```

Use the pinned environment/dependencies in `worker.sh`. On an allocated H100:

```bash
bash worker.sh a1
```

`submit.sh` contains one ACP worker on `computing-cluster-01e-02`, named profile
`loop`, 1 GPU + 8 CPU + 128 GiB, Spot, 3-hour running timeout and zero retries.
Worker preflight verifies the actual H100, CUDA and cuDNN. Driver library ordering
avoids CUDA error 803; all cuDNN components come from the PyTorch package.

All evidence is durable under `attempts/ATTEMPT/`. Stage subprocesses have a
30-minute limit and failure receipts. Existing attempt names are rejected.
Recovery with `bash worker.sh NEW --diagnostics-from /absolute/old/attempt` imports
only completed, checksummed, compatible Full diagnostic states. Every timing and
performance baseline is rerun on the new allocation. No automatic retry or job
submission occurs inside the Python pipeline. Do not modify a sealed experiment
after submission; create a new version for code changes.

The completed attempt writes `REPORT.md`, `VERIFICATION.json`, raw latency/error
CSVs, feature index, per-state receipts, masks, plots, and the frozen selection.
`INCOMPLETE.json` indicates an interrupted/failed pipeline, not a negative result.
CPU tests use synthetic tensors only and do not establish GPU correctness or speed.

Method references: [BAC paper](https://arxiv.org/html/2506.13456v2),
[official ACS implementation](https://github.com/ky-ji/BAC/blob/main/BACInfer/analysis/optimal_cache_scheduler.py).
