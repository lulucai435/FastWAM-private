# One-pass future-KV audit: preregistered protocol

Status: implementation and CPU validation; GPU measurements pending authorization.

## Scope

Four frozen LIBERO states: task 0, episode 0, planning index 0 from each
suite in the existing 558-state replay manifest. No environment is created or
stepped. No rollout, classifier, Dynamic-N modification, or H64 training.

H=32, action/video ratio=4, VAE temporal downsample=4. Single joint Video-DiT
prefill input `[current, epsilon1, epsilon2]`, with native temporal indices
0/1/2. Slot 1 covers +4,+8,+12,+16 actions; slot 2 covers +20,+24,+28,+32.
Current is clean (timestep 0); both future slots have sigma=1 (timestep 1000).
These future KV tensors are NOT denoised future observations.

Keep the existing first-frame-causal mask: current cannot see future; future
can see current and both future slots. Physically slice current K/V before
Action-DiT; never feed future K/V to Action-DiT, even as masked keys.

## Comparisons

Use the released checkpoint, frozen images/proprio/instruction, H32/N10,
sigma shift 5, and action seed 42. Generate future noise with independent local
CPU float32 generators, seeds 71 and 72. Run current-only and joint inference
in both eager BF16 and compiled BF16; compare only within the same mode.

Per layer and separately for K/V: relative L2, cosine similarity, max/mean
absolute difference, plus final normalized action chunk RMSE. PASS requires
every layer K/V relative L2 <=0.01 and cosine >=0.9999, and action RMSE <=0.001
for both seeds in all four states/modes, plus all structural checks. Thresholds
are declared before GPU results and must not be silently relaxed. These are
numerical equivalence criteria, not a behavioral/SR guarantee. Report raw values.

Check the default export path gives exactly the same action as ordinary
current-only inference. Record one prefill, ten Action-DiT calls, every layer's
Action-DiT cache shape, mask shape, identical conditioning and initial action
noise. Save full all-layer current and both future K/V for seed 71 in each
state/mode, together with actions/noise and SHA256; round-trip check future KV.

## Timing

Measure both C_A and C_C in the same run/mode on the actual prepared inputs.
Definition: all Video-DiT transformer layers in the prefill core, with no output
head. Excludes VAE/text encoding, prepare, cache copying/export, and Action-DiT.
Synchronize CUDA around each invocation; five warmup pairs followed by thirty
alternating-order pairs per state/mode. Record all samples, mean, median, p95,
C_C/C_A, and reject compilation inside the measurement window. Do not mix this
measurement with historical end-to-end planning latency.

## Planned resources (not yet authorized or submitted)

- Profile/workspace: `loop` / `share-space-01e`.
- Pool: `computing-cluster-01e` (display `computing_cluster_01e`), cn-sh-01e.
- One worker, specification `N6lS.Iu.I10.1`: 1 GPU, 22 CPU, 230 GiB RAM.
- SPOT, NORMAL priority, zero automatic retries, 3600-second worker timeout.
- Previous worker used H100 80 GB; verify actual hardware, do not infer from spec.
- Image: `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`.
- AFS `01995896-d54c-7816-90b3-0ce73bce9936`, `/L202500128` -> `/data`,
  `/share-folder` -> `/share`; preserve both exact mounts.
- New output: `/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_v1`.
- No duplicate job, no autonomous SPOT retry, no stop/change to other jobs.

## Files

- `src/fastwam/models/wan22/fastwam.py`: default-off `future_video_noise` argument.
- `experiments/libero/audit_one_pass_future_kv.py`: numerical audit, traces,
  matched timing, tensor serialization, and final English report.
- `tests/test_one_pass_future_kv.py`: real tiny Video-DiT/MoT/Action-DiT tests.
- This run directory: protocol, freeze utility, worker launcher and manifests.

Do not label the real-model audit PASS until the GPU artifacts are collected.
