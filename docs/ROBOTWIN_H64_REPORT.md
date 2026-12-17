# RoboTwin H64 — work in progress

H64 implementation and the 100-update adaptation pilot are complete. **Sufficient
long-horizon training and the H32/H64 success comparison remain unproven; H64 is not yet cleared for adaptive
compute integration.** No speedup or policy-quality claim is supported yet.

## Current plan: released H32 checkpoint → H64 fine-tuning

Submitted after explicit user `授权`: `pt-bf4o0yss`, 2026-09-29 17:49
Asia/Shanghai, initially CREATING. Source/dependency hashes and target/image/AFS
mounts verified. Single create only, no automatic retry; read-only monitor resumed.

Current gate: `TASK_SETUP_PLAN_V1.json`, single-GPU
Spot30-minute model-free full-task diagnostic. It verifies917 NumPy1.26.4 files,
the collision bridge and real rendering, then reuses the frozen evaluation
entrypoint's configuration assembly for clean/randomized task initialization at
the original initial seed4300000 (user seed42). No policy module/weights are
loaded. The diagnostic checks three RGB cameras and finite14D joint state,
then terminates before the entrypoint can write success-rate files.20 CPU tests
and actual simulator entrypoint import under the isolated NumPy1.26.4 passed.
Frozen `task_setup_source_v1`; shared environment and eval_source_v4 unchanged.
Full GPU task setup, expert admission and policy quality are not yet verified.

Latest outcome: V5 `pt-jshjb196` FAILED during the initial H32 clean robot setup;
zero policy episodes completed. Rendering/dependency gates and all17 H64 prior
checks passed. The new native crash is at mplib's
`Box(side=shape.half_size * 2)` in `convert_physx_component`, not rendering.
Installed mplib0.2.1 declares `numpy<2.0`, but evaluation inherited the project's
NumPy2.2.6. A model-free CPU Box call reproduces the same SIGSEGV. Isolated
NumPy1.26.4 (official PyPI wheel, separate `runtime_numpy126_v1` target) passes
float32/float64 Box construction, SAPIEN PhysX-to-mplib world conversion/update,
and torch/numpy, OpenCV and h5py data smoke tests. No shared venv, training pin,
planner algorithm or simulator semantics were modified.

Evidence: `EVAL_V5_DIAGNOSIS.json`, `PLANNER_NUMPY126_CPU_CHECK.json`, and
`scripts/check_robotwin_planner_cpu.py`, which rejects incompatible NumPy before
the native constructor. NumPy documents the corresponding
[1.x/2.x binary compatibility issue](https://numpy.org/doc/2.0/user/troubleshooting-importerror.html).
This CPU fix is **not** proof that complete robot/task initialization or GPU
evaluation now works. Validate the full task setup without policy weights next;
do not equate collision-box success with the requested H32/H64 quality result.
No new GPU job has been submitted.

V5 submitted after explicit user `提交`: `pt-jshjb196`, 2026-09-29 12:09
Asia/Shanghai, initially QUEUEING. Target/image/AFS/environment verified;
dispatcher `dispatch_v12` and read-only monitor track the finite attempt.
No automatic retries. Submission does not establish rollout success.

Plan: `EVAL_PREFLIGHT_PLAN_V5.json`, job name
`fastwam-h64-eval-preflight-v5-spot`, same one-GPU Spot2h/four-rollout target.
Frozen driver_v3 applies the successful process-local rendering configuration
and runs real rendering before planner imports or policy loading; unchanged
eval_source_v4 and checkpoints.20 CPU tests passed (`eval_render_gate_cpu_tests.xml`),
bootstrap bytes/hash and create-argument construction validated before the single
authorized create. This is still a workflow preflight, not the final policy-quality comparison.

Latest verified result: model-free rendering diagnostic `pt-0hqyfqu8` is
**SUCCEEDED** (fresh platform check 2026-09-29). CUDA allocation, original
RoboTwin `Sapien_TEST()` and instrumented same-settings camera readback all
passed. The latter returned a finite64x64x4 RGBA tensor. Thus the process-local
system libffi preload plus installed NVIDIA ICD selection is GPU-verified for
this minimal scene, not merely an import workaround. No policy was loaded and
no policy-quality result exists. Original diagnostic evidence remains under
`gpu_render_diagnostic_v2_spot`. The evaluation launcher now applies these same
environment changes and gates expensive imports/model loading on an actual
render self-test; renewed evaluation submission is still required.

V2 model-free rendering diagnostic submitted after explicit `提交V2`:
`pt-0hqyfqu8`, 2026-09-28 14:44 Asia/Shanghai. Verified one-GPU Spot target,
image, command, driver capability and AFS mounts; initially INIT. Hard worker
limit 15 minutes, one create only, no automatic retry or policy evaluation.
It uses process-local system libffi preload and explicit installed NVIDIA ICD,
with the unchanged frozen render diagnostic and RoboTwin self-test. Runtime
render success remains unverified. Evidence: `render_diagnostic_dispatch_v2`
and `RENDER_DIAGNOSTIC_APPROVAL_V2.json`.

Current outcome (2026-09-28): V4 `pt-4but9acf` failed at H32 simulator startup
with SIGSEGV, before any completed rollout. Its dependency/task imports and
17-check H64 prior audit passed. The following model-free diagnostic
`pt-v8porp1g` also reached platform FAILED, but isolated the crash: CUDA allocation
passed on H100 80GB/driver580.95.05; both original and instrumented render tests
segfaulted in `SapienRenderer()` immediately after a Wayland loader error for
`ffi_type_uint32@LIBFFI_BASE_7.0`. The worker contains NVIDIA ICD under `/etc`,
which SAPIEN's `/usr/share`-only presence check misses.

The shared `.venv` resolves to Conda Python with `$ORIGIN/../lib` RPATH and a
`libffi.so.7` link to `libffi.so.8.1.4`. A CPU-only `ctypes.CDLL` test reproduced
the same Wayland error despite system directories first in LD_LIBRARY_PATH;
process-local preload of system `/lib/x86_64-linux-gnu/libffi.so.7` made that
library load pass. This is a verified library-load workaround, **not a GPU
rendering fix yet**. No shared libraries, environment symlinks, checkpoints or
simulator semantics were changed. Evidence: `RENDER_DIAGNOSTIC_V1_FINDINGS.json`
and `gpu_render_diagnostic_v1_spot/{result,inventory}.json`, with crash logs.
The next short diagnostic requires renewed one-create approval; no automatic
resubmission or quality evaluation has been started.

The entries below retain the chronological history; earlier pending states are
superseded by the current outcome above.

V4 submitted after explicit user `提交`: `pt-4but9acf`,2026-09-28 01:45Asia/Shanghai.
Target/image/AFS mounts and platform graphics capability verified; runtime/results
pending, monitored by gpt-6-luna. `EVAL_PREFLIGHT_PLAN_V4.json` keeps the
same1GPU Spot2h/four-rollout scope, using frozen driver_v2 and unchanged
eval_source_v4. The worker now wires an isolated h5py overlay, validates all
pinned RECORD file hashes, and imports the actual simulator/task before loading
policy weights.10 CPU tests passed; actual103file verification plus simulator
entrypoint import passed (`EVAL_EXTRA_DEPS_CPU_IMPORTS.json`). Task-level CuRobo
CUDA initialization and rendering are still GPU-only checks, not claimed passed.
Approval `EVAL_PREFLIGHT_APPROVAL_V4.json`; dispatcher evidence `dispatch_v11`.
Exactly one create attempt; no automatic resubmission or additional training.

Latest verified outcome: `pt-6zmtcjbx` FAILED at simulator import, with zero
completed rollouts, because `h5py` was missing. Before that failure, its full-weight
H64 prior audit PASSED all17 checks: valid40x14 copied tail, four future KV slots,
one VAE encode/one five-slot video pass/10 action passes, finite values and cache
lifetime checks, and bitwise identical actions with/without KV export on the
tested held-out state. These are noisy sigma1 future KV, not denoised future
observations; prior usefulness and policy quality remain unverified.
Evidence: `gpu_eval_preflight_v3_spot/prior_audit/result.json` and
`EVAL_V3_DIAGNOSIS.json`.

Installed pinned h5py3.14.0 into an isolated `runtime_extra_deps_v1` directory;
shared venv and frozen sources unchanged. Actual simulator entrypoint import
now passes on CPU. Full task import still needs CuRobo CUDA extension initialization
and cannot pass this GPU-less CCI's architecture discovery; GPU render is likewise
unverified. No new GPU job has been submitted. A revised worker must explicitly
wire and verify the added dependency before a separately approved attempt.

Latest evaluation attempt: `pt-6zmtcjbx`, single-GPU Spot2h, submitted after the
user requested evaluation before any training changes. Previous `pt-fz9n7v3l`
FAILED before rollouts because standalone Hydra composition left
`EVALUATION.output_dir` dependent on uninitialized HydraConfig. Fixed by explicitly
resolving audit paths/controls before dataset IO;20 CPU tests passed, including
actual standalone config serialization. Frozen `eval_source_v4` changes only
`audit_h64_prior.py` among existing model/config/simulator/evaluation sources
relative to v2. Evidence `dispatch_v10`, plan/approvalV3. No freezing, LoRA or
additional training has been performed. Unused intermediate `eval_source_v3`
predates the final test fix and was never submitted.

Final step100 weights passed full CPU tensor scanning:1651tensors and
6,020,749,518elements all finite,3,475,315,101elements differ from release;
SHA256 `1c65f17226929f9272f588667008a81cef790d0b95aa50f4caebf6d39a35b1c3`.
Evidence `STAGE1_STEP100_FULL_WEIGHT_SCAN.json`; this is integrity evidence,
not policy-quality or optimizer/master-weight validation.

Latest: training `pt-vf3r8uly` SUCCEEDED with 100 updates and full checkpoints
at50/100; final loss0.1526. This is only6400 sampled windows out of6,011,575
training starts, approximately0.001065epoch, not a fully trained H64 policy.
The user requested evaluation of this checkpoint and suggested at least1epoch.
At measured0.48windows/s, one epoch is approximately145single-GPU days before
checkpoint/Spot overhead (93,931updates at effective batch64). A long run needs
a separately reviewed resource budget and scheduler plan; none was submitted.

The first evaluation create was rejected by ACP's1KB custom-environment limit;
no matching job existed on requery. After renewed user approval, v2 moves the
same environment into a hash-checked bootstrap script and retains NVIDIA driver
capabilities at platform level.27 CPU tests passed. Evaluation preflight
`pt-fz9n7v3l` was created on2026-09-27 20:52Asia/Shanghai with the same single-GPU
Spot2-hour scope. Target/image/AFS mounts verified; startup and results pending.
Plan/approval `EVAL_PREFLIGHT_*_V2.json`, evidence `dispatch_v9`, outputs
`gpu_eval_preflight_v2_spot`. Full policy-quality comparison is still outstanding.

User subsequently authorized the separate evaluation preflight with `提交`.
Approval is pinned in `EVAL_PREFLIGHT_APPROVAL_V1.json`: one Spot GPU, hard
2-hour worker limit, full-weight KV/tail audit and four matched smoke rollouts.
Submission waits for `pt-vf3r8uly` SUCCEEDED and verified100-step artifacts;
no GPU is allocated during that wait and no create retry is permitted.
This smoke test does not replace the full policy-quality comparison.

Stage 1 submitted after explicit user approval: `pt-vf3r8uly`, 2026-09-27
15:40 Asia/Shanghai. Single-GPU Spot, bs8 × accumulation8, LR1e-5, 100 updates,
full checkpoints50/100, hard8-hour worker limit, no automatic resubmission.
Starts from official H32 weights with a fresh 100-step schedule. Submission
target/image/AFS verified; platform RUNNING with real optimizer progress observed.
Worker runtime confirms one H10080GB, PyTorch2.7.1+cu128/CUDA12.8 and matching
source/initial-weight digests.32 additional H64 padding/tail/KV structural tests
passed (`stage1_parallel_structural_checks.xml`); these do not replace the
post-training full-weight audit or simulator success comparison.
Stage1 production data validation subsequently passed:6,011,575 training and
63,528 validation conditioning starts, including1,715,175/17,325 starts lacking
a full H64 future.12 boundary samples per split passed finite tensor, terminal
repeat and mask checks. Strict release MoT/proprio initialization completed before
optimizer creation, without restoring optimizer state. Resolved config confirms
bs8×accum8,100updates,save50,baseLR1e-5,BF16,H64,shift5,resume=null.
First update completed at2026-09-27 15:58:17 Asia/Shanghai:step1/100,
loss0.4064 (action0.2138,video0.1926),0.41samples/s,loggedETA04:15:10.
The inherited scheduler uses5warmup steps, then cosine decay; logged next LR
after step1 is3.6e-6, not evidence of a changed baseLR. No stage1 checkpoint is
expected until step50. These startup results do not establish convergence or
policy quality.
Frozen source `finetune_stage1_source_v1`; plan/approval `FINETUNE_STAGE1_*_V1.json`;
output `audit_runs/robotwin_h64/gpu_finetune_stage1_v1_spot`.
45 CPU tests passed. Periodic checkpoint saving skips the final-step boundary
so step100 is saved once by the final-save path. Quality evaluation remains pending.

On 2026-09-27 the user explicitly replaced original-recipe reproduction with
continued training from the released RoboTwin checkpoint to reduce compute.
The old 1024-effective-batch/five-epoch launcher below is historical, not the
current execution plan. H64 sampling/masking, three cameras, action/state dim14,
BF16, ratio4, release normalization/shift5, joint loss and architecture remain
unchanged. E24/N10 H32-versus-H64 quality evaluation and the 40-step tail/four-slot
audit remain required. This is an adaptation comparison, not a claim to isolate
horizon from additional fine-tuning exposure.

`robotwin_uncond_3cam_384.pt` is a weights-only checkpoint (source step 29355):
1649 MoT tensors and 2 proprio tensors. CPU/meta inspection verified all keys
and shapes against the actual full-size H64 modules. This proves structural
compatibility, not GPU loading, successful updates, or policy quality.

New task: `robotwin_uncond_3cam_384_h64_finetune`. Proposed single-GPU settings:
microbatch8 × accumulation8 = effective64, LR1e-5, ZeRO2 CPU optimizer offload.
`max_steps` must be supplied explicitly (or via `H64_FINETUNE_MAX_STEPS`);
there is no automatic five-epoch fallback. `FASTWAM_ROBOTWIN_INIT_CHECKPOINT`
selects the release weights. Frozen T5 is online to avoid the ~966 GB full text
cache; this memory configuration needs its own preflight before adopting bs8.

`init_checkpoint` now strictly validates complete MoT/proprio weights and loads
them before AdamW and DeepSpeed initialization. It resets optimizer/scheduler
progress rather than restoring the release's step number. Full-state Spot resume
instead sets `init_checkpoint=null` and supplies a state directory via `resume`.
The historical `.pt resume` path is not used for this fine-tune.

69 CPU regression tests passed (`finetune_initialization_cpu_tests.xml`),
covering strict key/shape rejection before mutation, parameter identity,
fresh-optimizer updates from loaded toy weights, initializer ordering before
AdamW/DeepSpeed, mandatory budget resolution, and the existing H64/data/probe
checks. CPU tests do not establish actual DeepSpeed master-weight correctness;
the released-weight GPU preflight remains required.

Prepared worker: `scripts/robotwin_h64_finetune_preflight_worker.sh`, bounded to
90 minutes, authentic dataset sampling, two updates/checkpoint plus full-state
resume to step3. User approved submission; job `pt-12iepuu5` was created on
2026-09-27 at 01:15 Asia/Shanghai. The one-GPU Spot target, image, command and
AFS mounts were verified. It subsequently reached platform `SUCCEEDED` and
passed the training/checkpoint/resume checks. Actual hardware was H100 80GB.
Frozen source: `finetune_preflight_source_v1`; plan/approval:
`FINETUNE_PREFLIGHT_PLAN_V1.json` / `FINETUNE_PREFLIGHT_APPROVAL_V1.json`.
The dispatcher is `dispatch_v6` with no automatic resubmission.

Completed preflight evidence:
`audit_runs/robotwin_h64/FINETUNE_PREFLIGHT_VERIFIED_PT_12IEPUU5.json`.
Supplementary CPU full-weight scan:
`audit_runs/robotwin_h64/PREFLIGHT_STEP2_FULL_WEIGHT_SCAN.json`.
The completed old preflight step2 has1651tensors/6,020,749,518elements,all finite;
763,853,955elements differ from the official release. Keys/shapes/dtypes and
file checksums were verified using mmap/chunked reads;15regression tests passed
for the checker `scripts/audit_robotwin_h64_weights.py`. This extends the older
six-tensor sample check without rewriting the original evidence. It does not
scan optimizer/master states, establish policy quality, or audit the current
stage1 checkpoint (not yet saved). Reuse the checker after completed saves50/100.
Strict release initialization preceded optimizer construction. Resolved configs
confirm bs8 × accumulation8, LR1e-5, online T5; checkpoints record 16/24 consumed
microbatches at steps2/3. Losses were 0.4064, 0.2713, 1.3636. Full model,
optimizer, scheduler, RNG and sampler restore is evidenced by logs. A bounded
CPU mmap comparison confirmed finite, changed tensors in the action input/head
and proprio projections after step2; it is not a full tensor-integrity scan or
full master-weight equality check.

The original completion marker's `microbatch-1` scope string was stale/hardcoded;
it is preserved unchanged and the separate audit records the actual settings.
The mutable generic verifier no longer claims a batch size it does not inspect.
The original throughput logger also omitted the accumulation factor; fixed in
the mutable trainer, without altering training math or original logs. 29 CPU
regression tests passed. The step1→step2 interval was 164 seconds for 64 samples
(~0.39 samples/s including real data and online T5), based on one interval only.
Thus the cached-fixture ~1.1 samples/s is not an appropriate wall-time estimate
for this path.

Next proposed stage (not submitted): same single-GPU Spot target/configuration,
100 optimizer steps (6400 samples), checkpoints at50/100, hard8-hour worker
limit, no automatic resubmission. Training alone is roughly4.6 hours if the
observed interval holds; initialization and checkpoint IO add overhead. This
is an initial adaptation stage, not a substitute for H64 quality evaluation or
evidence of sufficient convergence. Start from the release with the intended
100-step schedule; do not reuse the smoke's already-decayed 2-step scheduler.
Long-run step budget, checkpoint retention/storage and policy validation must
be reviewed after the exact-configuration preflight, not inferred from a tiny
smoke run.

Completed capacity probe `pt-81lmmrqe` (H10080GB, CPU optimizer offload,
cached-text fixtures): bs11 passed three steps; bs12 OOM in the forward pass.
Measured bs8/10/11 throughput was 1.11/1.32/0.96 samples/s after one warmup,
with only two measured steps each. These are not full-data/online-T5 throughput
or long-run stability measurements. Original artifacts remain unchanged under
`audit_runs/robotwin_h64/gpu_batch_probe_v2_offload_spot`.

## Changes

- `configs/task/robotwin_uncond_3cam_384_h64_1e-4.yaml` inherits the
  original-release unconditional RoboTwin task and changes raw `num_frames` from 33 to 65 for
  train/validation. Everything else is inherited: three cameras, 384×320 merged
  image, 14-dimensional action/state, BF16, frequency ratio 4, normalization,
  Wan/ActionDiT initialization, architecture, loss, optimizer, and five epochs.
  The explicit `robotwin_uncond_3cam_384_release_1e-4` profile restores original
  action train/inference shift 5; current upstream defaults changed to 1 in August.
- `RobotVideoDataset._get` now trims the proprio padding mask alongside the
  existing proprio tensor trim. No new start sampler or dataset restriction.
- `FastWAM.infer_action` derives future-KV slot count from horizon, action/video
  ratio, and the VAE temporal factor, replacing its H32/two-slot restriction.
  It exports each slot's KV and newly consumed frame offsets. Future KV remains
  the existing one-pass **sigma=1 noisy-future** representation, not a denoised
  future observation. Action-DiT still sees only current-frame KV.
- RoboTwin policy exposes a copied normalized previous-action tail, counts
  planning calls, and optionally logs per-episode diagnostics. It never feeds
  this tail into denoising. `EVALUATION.horizon_audit_enabled=true` enables logs.
- `experiments/robotwin/compare_horizons.py` checks complete task/condition/seed
  coverage, equal instructions, and explicit release sigma shift 5 in both
  episode logs, then reports overall/condition/per-task
  success, matched failures, and mean planning calls. Simulator code is untouched.
- Added pinned-asset staging, an H64 training launcher, and structural tests.
  Restored five missing RoboTwin runtime YAML files from the exact vendored
  revision; provenance is in `third_party/RoboTwin/task_config/README.fastwam.md`.
  Pre-existing unrelated worktree changes were retained.

## Sampling, padding, and time axes

The production `ResumableEpochSampler` permutes every dataset index. Both H32
and H64 retain `skip_padding_as_possible=false`; terminal starts are included.
LeRobot clamps each query to its own episode's last index and separately marks
out-of-range queries. Thus actions/states/decoded video repeat terminal values
without crossing episode boundaries. RoboTwin uses absolute joint actions and
no delta transform. Actions cover offsets 0…63; raw states/images cover 0…64.

| Tensor / slot | Actual temporal indexing at H64 |
|---|---|
| Action / aligned proprio | `[B,64,14]` |
| Video | `[B,3,17,384,320]`, offsets 0,4,…,64 |
| VAE latent | `[B,48,5,24,20]` for the released spatial/temporal factors |
| Current | offset 0 |
| F1 newly consumed frames | 4,8,12,16 |
| F2 newly consumed frames | 20,24,28,32 |
| F3 newly consumed frames | 36,40,44,48 |
| F4 newly consumed frames | 52,56,60,64 |

`VideoVAE38_.encode` consumes frame 0, then four-frame groups with causal
feature caches. Each future slot also depends on earlier context; it is not an
isolated endpoint encoding. Temporal patch size is 1; the 2×2 spatial DiT patch
gives 120 tokens per slot (600 total at H64). Full-size shapes above are derived
from code/config; released-weight GPU execution remains pending.

Existing loss masks are preserved: action MSE averages over valid actions;
video MSE excludes a latent slot only if **all four new sampled frames** are
padding. A partly valid group keeps its terminal-filled target. Entirely padded
future clips contribute zero video loss. This retains the released objective
and attention semantics; it does not promise padded input tokens never influence
valid predictions through attention. Only current proprio conditions the model.

## Historical reproduction verification and command (superseded)

`35 passed` in `audit_runs/robotwin_h64/cpu_tests.xml`: H32/H64 config equality
apart from horizon, full-episode index coverage, terminal repetition, mask
alignment, five causal VAE slots, H32/H64 one-pass KV export at N10, unchanged
actions within numerical tolerance, and the E24 tail. A tiny real 14-dimensional
DiT/MoT performs forward/backward and an optimizer step; padded target gradients
are zero. Launcher tests verify effective batch 1024 and reject unvalidated
multi-node topology or direct accumulation overrides. Random tiny CPU weights
establish structure, not policy quality.

Historical plan only; do not launch this reproduction command for the current
fine-tuning objective. It required extracting data, precomputing text with `scripts/precompute_text_embeds.py`,
and passing one-GPU and exact-scale two-step GPU/checkpoint preflights:

```bash
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FASTWAM_ROBOTWIN_DATA=/path/to/robotwin2.0
export FASTWAM_ROBOTWIN_STATS=/path/to/robotwin_uncond_3cam_384_dataset_stats.json
export FASTWAM_ACTION_BACKBONE=/path/to/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
export FASTWAM_TEXT_CACHE=/path/to/robotwin_text_cache
export DIFFSYNTH_MODEL_BASE_PATH=/path/to/models
H64_MICROBATCH=16 bash scripts/train_robotwin_h64.sh 8 /path/to/unique_h64_run
```

This is the prepared command, **not an executed training run**. Eight processes
are provisional until quota/hardware and exact-scale preflight are verified.
The released recipe used 64 GPUs × 16 samples (effective batch 1024); the launcher
preserves 1024 using gradient accumulation (8 on eight GPUs with microbatch 16).
This is supported by the [original config](https://github.com/yuantianyuan01/FastWAM/blob/2764a1ace96c7a3e5644c229647822bf7b36a532/configs/model/fastwam.yaml)
and the repository README's 64-GPU RoboTwin training description. The downloaded
H32 checkpoint records step 29355, BF16, and an action input projection of
`[1024,14]`. Initialization remains the released Wan plus interpolated ActionDiT bootstrap
(`resume=null`), not an unreported H32 fine-tune. If memory requires a smaller
microbatch, set `H64_MICROBATCH`; the launcher preserves effective batch with
accumulation. Record the chosen microbatch and measured GPU memory.

## Controlled success evaluation — pending

Evaluation preparation found and fixed an output-path bug: both single-task and
manager entrypoints previously discarded the configured parent path and wrote
under the source checkout. They now honor the full `EVALUATION.output_dir`
(relative paths remain relative to the source root), reject filesystem-root
destinations, and preserve separate clean/randomized log and config files.
Use distinct durable run directories for H32 and H64.27 H64/path regression
tests passed, followed by6 final path/guard tests using fake subprocesses; no
GPU or simulator was launched. Existing `eval_source_v1` and the running
training snapshot are unchanged. New `eval_source_v2` is now frozen and prepared:
982source files,content SHA256
`4f06d192b6a80c13b88b96c713a3d10156a0daa1207f73090717c9887ae3aa57`.
Source manifest,6expanded embodiment configs,dependency patch hashes and
asset/policy links were verified. Both arms will share this runtime; GPU rendering
and rollout remain unverified. No evaluation job has been submitted.

Prepared (not approved/submitted) evaluation preflight:
`EVAL_PREFLIGHT_PLAN_V1.json`, frozen worker driver `eval_preflight_driver_v1`,
using `eval_source_v2` and the verified dependency overlay. SingleGPU Spot,
hard2-hour bound, no automatic retry. Submission checks `pt-vf3r8uly` is
SUCCEEDED and its100-step artifacts verify before any allocation. The worker
checks source/runtime/checkpoint provenance, performs the full-weight H64
KV/40-step-tail audit, then runs click_alarmclock H32/H64 E24/N10/sigma5,
one episode per clean/randomized condition (4rollouts total). Matched seeds and
instructions are checked. This is workflow validation, not the requested final
policy-quality comparison.19CPU configuration/path/dispatch checks passed;
GPU execution requires the separately requested approval.

Training monitor recovery: the initial local dispatcher handle disappeared,
but an independent ACP query confirmed `pt-vf3r8uly` remained RUNNING. The
read-only `monitor_robotwin_h64_finetune.py` now tracks the same job and checks
finite,contiguous progress without any create/copy/stop/retry actions;6CPU tests
passed. At16:28:59 Asia/Shanghai training reached15/100,loss0.3695,ETA03:08:33.
The original training source and ACP job were not changed or restarted.

Use the existing RoboTwin manager twice, H32 with the released checkpoint and
H64 with the final trained checkpoint. Both use seed 42, unseen instructions,
all current tasks, 100 episodes per task/condition, clean and randomized,
`EVALUATION.replan_steps=24`, `EVALUATION.num_inference_steps=10`, and
`EVALUATION.horizon_audit_enabled=true`, with `EVALUATION.sigma_shift=5.0`
for **both** arms. Explicitly set action horizons 32/64
and the matching task configs. Use identical simulator assets, runtime, stats,
GPU settings, and worker concurrency. Pair by accepted seed and instruction.

| Metric | H32 E24/N10 | H64 E24/N10 |
|---|---|---|
| Overall / clean / randomized success | Not run | Not run |
| Per-task success / matched failures | Not run | Not run |
| Mean planning calls per episode | Not measured | Not measured |
| Previous-action tail after 24 executed actions | 8 | 40 |

The wrapper test verifies the next replan exposes exactly `A_t[24:64]` in
normalized units, clears it on reset, and does not reuse it. Its usefulness as
a **policy-quality prior** remains unproven until training/evaluation finish.
E24 is not a native latent endpoint; the four slots end at 16/32/48/64. No
allocator, classifier, dynamic N, prior-guided denoising, H96, or simulator
semantic changes were added. E16 remains optional and has not been evaluated.

For the separately approved post-training full-weight audit, run from a fresh
frozen source snapshot containing the audit entrypoint (not the already-approved
preflight snapshot):

```bash
PYTHONPATH=src:. python -m experiments.robotwin.audit_h64_prior \
  --checkpoint /path/to/trained_h64.pt --dataset "$FASTWAM_ROBOTWIN_DATA" \
  --stats "$FASTWAM_ROBOTWIN_STATS" --output /path/to/new_h64_prior_audit
```

It uses a real held-out state, BF16/H64/N10/shift5; derives future-noise shape
from actual VAE output; measures one VAE encode, one five-slot Video-DiT pass,
and ten Action-DiT passes; verifies four finite KV slots, time offsets, cache
lifetime, and the copied 40-step tail. Action equivalence limits are fixed at
RMSE 0.001 / max absolute error 0.01 before a full-weight run. It records checkpoint
hash/step and checks without executing environment actions or claiming policy
quality. Pair that checkpoint with the completed H64 training provenance; simply
passing an H32 checkpoint with H64 inference is not evidence of H64 training.
This audit has only structural CPU coverage so far; GPU execution is pending.

## Execution status / remaining gates

The current CCI is CPU-only; PyTorch reported CUDA 304 after the required
library-path exports (not error 803). This is not a usable GPU training worker.
RoboTwin data, its released H32 checkpoint, task configs, simulator assets, and
simulator Python dependencies were initially absent. The official pinned H32
checkpoint and normalization stats are now SHA256-verified in
`data/robotwin_h64_assets/release`; the 12,041,813,092-byte checkpoint has SHA256
`776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63`.
All eight dataset archive parts (79,086,430,980 bytes) are downloaded and have
passed official SHA256 verification, recorded in `download_manifest.json`.
Extraction is complete: 110,004 files, 79,933,646,123 bytes. Actual metadata
confirms 27,500 episodes, 6,075,103 frames, 82,500 camera videos, 50 FPS, and
14-dimensional actions/state. Full episode-boundary decoding and GPU training
remain unverified. Download is not training progress.
A streaming inventory checked all 27,500 parquet and 82,500 video files are
present/nonempty; episode lengths sum exactly to 6,075,103 frames (length range
74–1,084). There are 1,732,500 starts without a full H64 action target; those must
remain in sampling, with padding. Evidence: `dataset_file_inventory.json`.
An early CPU decoding smoke test passed for all three cameras of episode 11000
(50 FPS, 17 H64-spaced samples and two identical terminal reads). The current
environment cannot load TorchCodec; the existing torchvision/PyAV fallback
succeeded without changing dependencies or the pipeline. This is not the full
episode-boundary/padding gate; details are in `cpu_video_decode_smoke.json`.
The nine existing Wan initialization, text-encoder, VAE, and tokenizer files
have been independently checked against official repository checksums/sizes;
`audit_runs/robotwin_h64/pretrained_verification.json` records providers,
revisions, resolved paths, and SHA256 values. Converted VAE/UMT5 weights use the
[official ModelScope repository](https://www.modelscope.cn/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/summary),
not a same-named Hugging Face repository. No model weights were changed.
The missing task configs have now been restored. Simulator assets are
pinned to `TianxingChen/RoboTwin2.0@3dc3b798668feb99ac61cc9086d84cbcc3d79186`
and tracked separately in `simulator_download_manifest.json`. All three archives
are now downloaded, SHA256-verified, and extracted, retaining the original
archives. This is asset readiness, not simulator rollout validation.
An existing simulator-dependency bundle was independently SHA256-verified and
extracted into an isolated overlay; nine simulator packages import on CPU.
CuRobo/CUDA/rendering are untested. The vendored install script's prescribed
Sapien UTF-8 and mplib screw-plan patches have been applied in this overlay;
before/after hashes and the exact scope are recorded in its
`ROBOTWIN_SETUP_PATCHES.json`. No additional planner or simulator edits were made.
The overlay is not yet
an approved evaluation runtime; both comparison arms must use the same verified
runtime and official setup patches, without additional simulator changes.

Pins: [Fast-WAM release](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705),
[RoboTwin data](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam/tree/aac262c35d02cc71b2f6ef670bd65fd9f2bb2547).
The vendored simulator identifies upstream commit
`bf44be51cf5717a5595ce59447f2cf5263d2aa95`; restore missing configuration from
that revision. Follow the [official simulator setup](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)
and verify rendering before either comparison arm.

Loop profile `loop` can read workspace `share-space-01e`. A completed prior
FastWAM job (`pt-4zo5ysvz`) identifies pool `computing-cluster-01e`, image
`registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`,
and one-worker spec `N6lS.Iu.I10.1`. These are discovery evidence, not a new
allocation or verified member quota. The live CCI definition confirms this is
CPU-only app `app-0tan0svc`, with AFS `/L202500128` mounted as `/data` and
`/share-folder` as `/share`, matching the prior GPU worker's mounts.

The one-GPU preflight script validates real episode boundaries, encodes only consumed batch texts,
runs two microbatch-1 steps with CPU optimizer offload, and resumes for a third.
It requires finite logged losses and checks global steps in saved trainer state.
It does not substitute for the exact-scale preflight or formal recipe. Source
snapshot v1 predates the corrected release profile and must not be launched;
v2 was held before submission due to unbounded text preprocessing; v3 is the revised
**training preflight** snapshot with on-demand frozen text encoding. The separate
`audit_runs/robotwin_h64/eval_source_v1` includes the sigma-log guard and vendored
simulator: 972 source files, content SHA256
`b9098bba9439e4a111c5bd64d1c78f538e80e44c74f7c0b74a1504482bd97870`.
Its shared H32/H64 runtime links verified textures/objects and uses a private
embodiment copy with six official path-template expansions; source hashes remain
unchanged. GPU rendering and rollouts are still unverified. The user has explicitly approved
the one-GPU preflight under the Loop Cluster skill's billable-resource rule.
A one-shot dispatcher was held before any GPU creation because extracted metadata
contains **921,032 unique task texts**: v2 would first produce about 966 GB of BF16
embeddings before file overhead. The user approved the bounded on-demand revision
with “提交” on 2026-09-26. The held local v2 dispatcher was terminated without
submitting or stopping a GPU job. V3 keeps the existing text encoder frozen/in eval
mode, the same prompts and tokenizer, and the same finite 2+1 steps; the formal
training recipe is unchanged. Downloads and extraction are complete.
Current submission state and the eventual job ID are recorded separately in
`audit_runs/robotwin_h64/dispatch_v3/`. Do not launch v2. This approval does not
cover full training or evaluation allocations.

V3's single create attempt at 2026-09-26 06:40:58 UTC returned SCO exit code 70.
Two subsequent exact-name queries found no job; no GPU preflight output exists.
The original wrapper discarded captured CLI stderr, so the exact cause is not
established. Sanitized failure capture was added for future attempts; no retry
was made and the frozen worker source remains unchanged.

The subsequent user-authorized retry exposed a local CLI serialization error:
the runtime requires `--env=KEY:VALUE`, despite its bundled help showing `KEY=VALUE`.
After correcting only that transport format, the same v3 request reached the
backend at 2026-09-26 07:00:40 UTC and was rejected with HTTP 429 /
`MEMBER_QUOTA_EXCEEDED` for 22 CPU, 230 GiB RAM, 1 GPU. An exact-name query again
returned no job. No worker was allocated, no training ran, and no quota type,
resource target, source snapshot, environment values, or existing jobs were changed.
Evidence: `audit_runs/robotwin_h64/dispatch_v3_retry2/create_failure.json`.

The user subsequently authorized Spot quota. The same frozen v3 preflight was
submitted successfully as `fastwam-h64-preflight-v3-spot1` / `pt-3yylaz1y` at
2026-09-26 07:03:14 UTC, initially `STARTING`. Post-create verification confirmed
Spot, the intended one-GPU specification, image, command, environment and AFS
mounts. Output: `audit_runs/robotwin_h64/gpu_preflight_v3_spot1`; monitor evidence:
`audit_runs/robotwin_h64/dispatch_v3_retry3`. No automatic resubmission is enabled.
Submission alone does not establish successful hardware/data/training/resume gates.
The worker subsequently reached `RUNNING`; hardware/runtime artifacts verify
one NVIDIA H100 80GB HBM3 and successful CUDA initialization with PyTorch
2.7.1+cu128.

The job ultimately reached `FAILED` after both training phases wrote their
checkpoints. Its final verifier required the literal `[train]` prefix, but
`RichHandler(markup=True)` removed that prefix. Replaying the original verifier
against the actual logs reproduces `AssertionError(('train', []))`.

The corrected verifier and dispatcher share a parser for the stable
`epoch/step/loss` payload, including ANSI-colored and whitespace-wrapped records.
CPU-only post-hoc verification passed using the existing outputs:
training steps 1, 2 (loss 0.7637, 12.6942), full-state resume to step 3
(loss 2.3839), production train/validation boundary checks, nonempty weights and
model/optimizer/scheduler/RNG files, and matching trainer global steps 2 and 3.
Resume logs confirm full model/optimizer and dataloader-progress restoration.
Checkpoint tensors were not fully scanned; real resume and on-disk files are the
evidence. 29 regression tests passed, including missing/duplicate steps,
nonfinite losses, incomplete checkpoints, and preserving failed-job history.
Evidence: `audit_runs/robotwin_h64/PREFLIGHT_REVALIDATED_PT_3YYLAZ1Y.json` and
`audit_runs/robotwin_h64/preflight_parser_fix_tests.xml`.
The platform job remains `FAILED`; no original completion marker was fabricated,
and its frozen v3 source, logs and checkpoints remain unchanged. No GPU rerun was
needed. This passes the artifact checks for the single-GPU smoke only, not the
exact-scale training gate or policy-quality evaluation.

Single-GPU capacity measurement (user-requested before deciding GPU count):
`pt-y8tow70n`, single H100 80GB Spot, frozen `batch_probe_source_v1`, BF16/H64,
released ZeRO-2 with **no optimizer offload**, no gradient checkpointing, and
four real full-horizon samples with pre-encoded frozen text contexts. The probe
uses the production trainer, fresh processes per candidate, one warmup plus two
timed optimizer steps; it disables checkpoint writes and excludes dataset decode
and text encoding from measured throughput. The bounded batch search is 1..32.
39 offline tests passed before submission.

Batch **1** reached model/optimizer initialization but raised CUDA OOM during
the first forward/backward/optimizer iteration, before any completed training
step. The failed allocation requested 22.43 GiB with 8.03 GiB device memory free.
No larger candidate was run, no throughput was reported, and no configuration
was silently changed. This establishes no passing batch for this particular
single-GPU no-offload setup; it does **not** establish the batch capacity of
multi-GPU ZeRO-2 (which shards optimizer state) or CPU-offloaded training.
The earlier successful batch-1 smoke used CPU optimizer offload and is not
contradictory. Evidence:
`audit_runs/robotwin_h64/gpu_batch_probe_v1_spot/BATCH_CAPACITY.json` and
`audit_runs/robotwin_h64/gpu_batch_probe_v1_spot/bs1/result.json`.
The proposed eight-GPU/microbatch-16 setup remains unmeasured and unsubmitted.

Diagnostic follow-up: the original probe caught the OOM but did not save its
traceback, so the allocation cannot be attributed to forward, backward, or
optimizer update from the preserved evidence. The mutable probe now records
exception type, message, and traceback for both CUDA OOM and other failures;
non-OOM failures still abort the sweep. It does not capture frame locals or
change training settings. 33 CPU tests passed, including traceback retention
and both exception paths (`batch_probe_traceback_cpu_tests.xml`). This change
has not run on a GPU; the v1 frozen source and original job outputs are unchanged.

Outstanding: review and run a bounded H64 fine-tuning schedule; full-weight H64 KV/tail
audit; matched E24/N10 evaluation; assess degradation and replace this pending
results table with measured results before recommending integration.
