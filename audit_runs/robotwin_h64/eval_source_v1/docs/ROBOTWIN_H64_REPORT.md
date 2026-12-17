# RoboTwin H64 — work in progress

H64 implementation and CPU structural checks are ready. **Training and the
H32/H64 success comparison are not complete; H64 is not yet cleared for adaptive
compute integration.** No speedup or policy-quality claim is supported yet.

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

## Verification and training command

`35 passed` in `audit_runs/robotwin_h64/cpu_tests.xml`: H32/H64 config equality
apart from horizon, full-episode index coverage, terminal repetition, mask
alignment, five causal VAE slots, H32/H64 one-pass KV export at N10, unchanged
actions within numerical tolerance, and the E24 tail. A tiny real 14-dimensional
DiT/MoT performs forward/backward and an optimizer step; padded target gradients
are zero. Launcher tests verify effective batch 1024 and reject unvalidated
multi-node topology or direct accumulation overrides. Random tiny CPU weights
establish structure, not policy quality.

After extracting data, precomputing text with `scripts/precompute_text_embeds.py`,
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

## Execution status / remaining gates

The current CCI is CPU-only; PyTorch reported CUDA 304 after the required
library-path exports (not error 803). This is not a usable GPU training worker.
RoboTwin data, its released H32 checkpoint, task configs, simulator assets, and
simulator Python dependencies were initially absent. The official pinned H32
checkpoint and normalization stats are now SHA256-verified in
`data/robotwin_h64_assets/release`; the 12,041,813,092-byte checkpoint has SHA256
`776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63`.
Dataset download is underway; checksums and completion go to
`download_manifest.json`. Download is not training progress.
The missing task configs have now been restored. Simulator assets are
pinned to `TianxingChen/RoboTwin2.0@3dc3b798668feb99ac61cc9086d84cbcc3d79186`
and tracked separately in `simulator_download_manifest.json`. All three archives
are now downloaded and SHA256-verified; extraction is running, retaining the
original archives. This is asset readiness, not simulator rollout validation.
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

The one-GPU preflight script validates real episode boundaries, precomputes text,
runs two microbatch-1 steps with CPU optimizer offload, and resumes for a third.
It requires finite logged losses and checks global steps in saved trainer state.
It does not substitute for the exact-scale preflight or formal recipe. Source
snapshot v1 predates the corrected release profile and must not be launched;
v2 is the intended reviewed **training preflight** snapshot. The later evaluation
sigma-log guard is outside v2 and must be included in the eventual evaluation
snapshot together with the vendored simulator. The user has explicitly approved
the one-GPU preflight under the Loop Cluster skill's billable-resource rule.
A one-shot dispatcher is running on the existing CPU CCI: wait for verified data,
extract, create that exact preflight once, verify the allocation, and monitor it.
No GPU is reserved while waiting. Current state and the eventual job ID are in
`audit_runs/robotwin_h64/dispatch_v2/`; at dispatcher startup no H64 job had been
submitted. This approval does not cover full training or evaluation allocations.

Outstanding: finish/extract/validate assets; run the approved one-GPU preflight;
approve and run exact-scale preflight with verified quota; five-epoch training; full-weight H64 KV/tail
audit; matched E24/N10 evaluation; assess degradation and replace this pending
results table with measured results before recommending integration.
