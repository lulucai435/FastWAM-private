# BAC mechanisms ported to FastWAM

User request: 可以跑下完整的BAC试试看.

This experiment implements all three requested BAC mechanisms: submodule residual
caching, Adaptive Caching Scheduler (ACS), and Bubbling Union Algorithm (BUA).
It is a FastWAM adaptation, NOT reproduction of the original DP-T benchmark.

## Method mapping and pinned references

Paper: https://arxiv.org/html/2506.13456v1 (June 2025 original).
Official code: https://github.com/ky-ji/BAC commit
82029a6fb0573fd07f4b26088219b0eb5ccc5a67. Relevant MIT files are vendored as reference.
The official executable ACS uses anchored pairwise similarities and contiguous
segmentation. We follow that implementation (unit-tested for identical schedules),
rather than the ambiguous consecutive-similarity notation in v1 Eq.4-9.
BUA uses Eq.13-14 and k=5 from the original paper, not README's k=3 example.

FastWAM has 30 layers, each mapped to:
1. Joint attention: action queries over concatenated video and action KV.
2. Context cross-attention (not a separate video-only attention).
3. FFN.
We cache actual additive residual branches, including timestep gates for 1 and 3.
We do not cache hidden-state differences, which introduce BF16 cancellation.
All-fresh eager output must be bitwise identical to native on all 36 calibration
states; GPU gates also check changed noise and cache reset.
Graph buffers copy all live inputs and each replay begins with fresh local caches.

## Protocol

Same frozen checkpoint/source, BF16, RoboTwin, H32 N10 sigma_shift5 as prior audit.
Same 108 historical states: 36 calibration, 36 validation, 36 test, separated by
episode but sharing 12 tasks. This is not an unseen-task evaluation or pristine
blind test. No new backbone training or simulator SR in this offline comparison.

For a controlled comparison to prior Global50, average per-state full branch
cosine matrices and pairwise L1 errors across the same 36 calibration states.
This global multi-task aggregation differs from BAC's original task-specific
calibration. It is declared explicitly, not attributed to the original paper.

Budgets: 3, 5, 7 fresh calls per submodule out of 10, including step zero.
For each budget, run ACS only (k0) and ACS+BUA (k5). BUA adds refreshes and may
reduce speed. Save pre/post masks and counts per module type; these counts are
NOT FLOPs and do not establish matched cost.

Validation: native eager plus prior whole-layer Global50 and all six candidates.
Select k5 candidate with largest skip count among those whose mean AND P90 action
RMSE are <= whole50. If no candidate qualifies, select smallest mean RMSE only
as a diagnostic fallback, explicitly marking failure of the quality gate.
Freeze selection and hashes before any test execution.

Test: native eager reference, Compile+Graph Full, Compile+Graph whole50,
Compile+Graph chosen BAC, and same pre-BUA-budget ACS-only ablation.
Each timed group starts a fresh process on the same GPU. Three warmups per input,
five randomized-order wall timing repeats, two separate action-loop event repeats.
Compare all test outputs to native eager; compare CG to same-schedule eager on
all 36 states plus changed-noise/observation probes; forbid compilation/recapture
during timing. No instrumentation or feature copies in the main wall timing pass.

Scope: model latency through CPU action return; excludes simulator, image
preprocessing and model loading. Compile/capture setup costs are recorded separately.
Conclusions must distinguish speed, offline action deviation, and unmeasured SR.

## Execution

One finite ACP job in computing-cluster-01e-02, 1 GPU / 8 CPU / 128 GiB, Spot,
maximum 3 hours, no automatic retries. Host driver libraries precede CUDA compat.
The existing audited cuDNN 9.7.1 environment is reused. All code and dependencies
are hash-sealed before submission; production source and prior audits stay intact.
