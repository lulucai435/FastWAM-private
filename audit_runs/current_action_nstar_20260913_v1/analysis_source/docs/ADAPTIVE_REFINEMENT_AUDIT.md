# Fast-WAM adaptive action refinement feasibility audit

This directory contains an inference-only audit. It does not train or finetune
Fast-WAM, build an adaptive predictor, consume Video-DiT features, or implement
the proposed final method.

## Baseline facts from the inspected implementation

- Official Fast-WAM source commit: `7faa71108368fbb3b6885649f112af607427a2d4`
- Official LIBERO source commit: `8f1084e3132a39270c3a13ebe37270a43ece2a01`
- Released checkpoint SHA-256: `1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579`
- Dataset-statistics SHA-256: `30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638`
- Action horizon `H`: 32 (`data.train.num_frames - 1`, with `num_frames: 33`)
- Actions executed before replanning `E`: 10 (`EVALUATION.replan_steps`)
- Action dimension `D`: 7 (six arm dimensions plus gripper)
- Normal Action-DiT refinement count `N_max`: 10
- Released-checkpoint action scheduler shift: `5.0` via the documented evaluation override
- Normal action generation: `FastWAM.infer_action` in
  `src/fastwam/models/wan22/fastwam.py`
- Initial action state: Gaussian noise generated on the configured random device;
  the released evaluation path passes the fixed global seed to each action call
- Flow convention: `x_sigma = (1-sigma) * clean + sigma * noise`; inference runs
  from `sigma=1` (noise) toward `sigma=0` (clean)
- Integration: explicit Euler, `sample <- sample + velocity * delta_sigma`
- Execution selection: `action_chunk[:replan_steps]` in
  `experiments/libero/eval_libero_single.py`
- Normalization: model output is in normalized action space; the evaluator calls
  the action field normalizer's `backward`, converts the gripper convention, then
  optionally binarizes the gripper before environment execution

## Audit behavior

When `AUDIT.enabled=true`, every normal full-step control chunk is recorded with
task/episode/chunk identity, environment step, replay observation, normalized and
execution-space actions, executed-action count, initial noise, exact schedule,
and termination/success data. The normal full-step action is generated first and
is the only action source for the environment. Oracle calls occur afterward and
cannot replace the baseline action.

Experiment A uses consecutive baseline chunks from the same episode. Experiment C
uses proper same-noise schedules for every NFE from 1 through 10. Experiment B
uses the old normalized tail as a clean-action prior. The prior is left-aligned;
newly exposed far-future positions are explicitly zero-filled in normalized action
space. A warm state starts at the requested flow sigma, and its shifted schedule
is truncated mathematically from that sigma to zero. `sigma=0` is direct reuse and
therefore has zero actual refinement calls; `sigma=1` is exactly the cold control.

## Commands

The single-GPU preflight reproduces one standard released-checkpoint LIBERO
episode and runs the local audit tests:

```bash
FASTWAM_PREFLIGHT_OUTPUT=/data/ckpt/FastWAM/audits/<attempt>/baseline \
  bash scripts/run_adaptive_refinement_preflight.sh
```

After the preflight succeeds, the bounded audit runs three episodes on task 0 of
each of the four standard suites. It evaluates oracle alternatives at the first
eight replans per episode and writes the A/B/C raw tables, plots, summary, and
report:

```bash
FASTWAM_AUDIT_OUTPUT=/data/ckpt/FastWAM/audits/<attempt>/audit \
  bash scripts/run_adaptive_refinement_audit.sh
```

The task list is `experiments/libero/adaptive_refinement_tasks.txt`. The primary
analysis outputs are under `<audit>/analysis`; raw episode records and replay
observations are under `<audit>/adaptive_refinement_audit`.

ACP compute containers do not expose the EGL platform-device extension in the
selected image. The run scripts therefore use the repository-local Ubuntu
`libosmesa6` extraction under `.deps/osmesa` for deterministic software
offscreen rendering while keeping Fast-WAM inference on CUDA. This fallback was
validated by constructing the selected LIBERO task, restoring an official init
state, and rendering a non-empty 256x256 observation before GPU submission.

## Completed run and verification

The completed run is `/data/ckpt/FastWAM/audits/20260912_034314/audit`.
Its [report](/data/ckpt/FastWAM/audits/20260912_034314/audit/analysis/REPORT.md)
links all A/B/C figures and raw tables. The [completion audit](AUDIT_COMPLETION.md)
maps the requested deliverables to their evidence.

Recompute the analysis without a GPU using:

```bash
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MPLCONFIGDIR=/tmp/fastwam-matplotlib
.venv/bin/python experiments/libero/analyze_adaptive_refinement_audit.py \
  --input /data/ckpt/FastWAM/audits/20260912_034314/audit \
  --output /data/ckpt/FastWAM/audits/20260912_034314/audit/analysis \
  --tolerance 0.01 --selected-nfe 2 --selected-warm-sigma 0.75
.venv/bin/python experiments/libero/verify_adaptive_refinement_audit.py \
  --input /data/ckpt/FastWAM/audits/20260912_034314/audit \
  --analysis /data/ckpt/FastWAM/audits/20260912_034314/audit/analysis
```

The verifier checks all 188 saved observations and baseline action records,
official initial states, action execution and normalization, seed-42 noise,
the released 10-step schedule, the 83 aligned priors, and independently
recomputes all 2,610 oracle metric rows in float64. It also verifies the paired
grid, required-NFE failures, sensitivity tables, and headline summary.

The selected sigma/NFE and tolerances are exploratory choices from the observed
grid. B plots use the same 83 states for cold and warm curves and distinguish
requested NFE from the zero-cost sigma=0 reuse case. Required-refinement plots
state coverage, including warm states that never reach the threshold. Trajectory
figures include two episodes from each task. These checks establish record and
analysis consistency; they do not turn cached identity controls into repeat
model evaluations or measure closed-loop performance of the alternatives.
