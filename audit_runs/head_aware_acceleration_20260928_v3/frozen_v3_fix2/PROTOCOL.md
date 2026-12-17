# FastWAM head-aware acceleration audit v3 — fixed protocol

The complete request is preserved in `REQUEST.md`. This run uses the original
FastWAM checkpoint and v2 frozen observations; it does not train or step a
simulator. `../source_v3_fix1` is a hash-pinned snapshot of the current worktree,
including its default-off future-video option. Its base commit is
`7faa71108368fbb3b6885649f112af607427a2d4`; nine worktree overlays and
all 214 source hashes are enumerated in `../source_v3_fix1/SOURCE_MANIFEST.json`.
All layer, head, query and token indices are zero-based.

## Gate A, executed first

Select the middle planning state from episode 0 of each of the 12 tasks by
sorting the three state keys in the v2 manifest. Validate each archived
observation hash, raw-proprio reconstruction, normalized proprio, and original
compiled action. Use the original `eval_libero_single._predict_action_chunk`
interface with its original image preprocessing, normalization, action
postprocessing and production `compile_action_infer=true` path. Supply the
archived initial noise through a thin argument adapter; do not install an
observer or change compiled model source. Keep H32, N10, sigma shift 5 and
original schedule. Verify `replan_steps=10` from the resolved config; this is
the executed action prefix E. Batch size is one, BF16 as production.

Warm all 12 states for at least 10 full rounds after initial compilation.
Require two final rounds with no new Dynamo graph, and no new graph during
formal timing. For each state, take three fully synchronized policy timings
from input observation to returned postprocessed action, with profiler off.
Separately take three N10 action-denoising timings using the same compiled
model and frozen input. The denoising interval begins after video/text/proprio
conditions and video K/V prefill; it includes all ten Action-DiT calls and
scheduler steps. Synchronize once at the start boundary and at the end, never
between steps. Report CPU wall time and GPU stream event time. The denoising
timing run is separate from the uninstrumented policy timing.

Then profile one middle state per suite for diagnostic attribution only. Store
per-op exclusive GPU and CPU time, input shapes, and counts. An Action mixed
SDPA event is identified only by Q `[1,24,32,128]` and K/V
`[1,24,130,128]`, with 300 calls expected for N10×30 layers. Parent/child
scope totals are never added. If compilation obscures any target events,
report mixed-attention attribution as unknown rather than infer a favorable
fraction. The optimistic `1/(1-f)` screen uses identifiable target attention
GPU time divided by the same state's unprofiled median policy wall time; it is
an upper-bound engineering screen, not a measured speedup prediction. If all
four suites are attributable and their optimistic upper bounds are below
1.05×, skip large kernel development but still do Gate B.

Profile all other operators where names and shapes permit, leaving fused or
ambiguous kernels unclassified. A separate synchronized diagnostic call per
suite records nonoverlapping Python boundaries for preprocessing/transfer,
VAE, text encoding, Video-DiT prefill, N10 Action denoising plus scheduler,
and postprocessing; remaining time is reported as other. These boundaries
add synchronization overhead and cannot be substituted for formal latency
or added to profiler kernel totals. Formal latency never comes from either
diagnostic run. Record compile count, backend, version, hardware, peak memory,
warmup count, per-state samples, median and P90.

## Later stages fixed by the request

Gate B independently tests L28/H8 ACTION_ONLY, L17/H14 VIDEO_ONLY and
L29/H23 VIDEO_PLUS_LOCAL_ACTION (radius 2) on the same 12 states. Mask only
actual visible connections after normalization/RoPE, renormalizing the single
surviving joint softmax. Eager, production, sham, group-full (if applicable)
and actual intervention controls remain separate.

If Gate B passes, Gate C uses only episode 0 archived v2 joint P. For each
head and candidate mode, compute P99 deleted mass across discovery
state/step/query records. At fixed tau 0.001/0.01/0.05, choose the eligible
mode with the fewest retained connections; otherwise FULL. Ties resolve in
fixed mode order ACTION_ONLY, VIDEO_ONLY, VIDEO_PLUS_LOCAL_ACTION, FULL.
Freeze every assignment before evaluating episodes 1–2. Compare FULL,
HEAD_AWARE, within-layer RANDOM_ASSIGNMENT (seeds 3407/3408/3409), and
UNIFORM_BUDGET with exact visible-key counts checked per layer/query.
All 108 states retain full N10 actions for each evaluated setting. Normalized
H32, first4 and firstE errors, channel and gripper changes, task and tail
statistics are measured against the corresponding numerical FULL path.

Gate D may use grouped, physically shorter K/V only if Gate A leaves cost
headroom and Gate C shows a worthwhile fidelity/budget setting. A dense mask
alone is a correctness simulation. No comparison may substitute an eager
baseline for original compiled production FULL. Negative results and
unattributable cost are reported without changing thresholds or widening the
candidate family.

GPU jobs use the existing `loop` profile, AFS mounts and existing image,
one H100-class GPU per worker (verified at runtime), Spot and zero automatic
retries. Each stage has a finite wall clock cap and unique completion marker.
