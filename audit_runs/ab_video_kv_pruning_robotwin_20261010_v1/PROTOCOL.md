# RoboTwin A/B Video-KV pruning: fixed 50% and 25% retention

The user's request to repeat the experiment on RoboTwin supersedes the earlier LIBERO-only restriction. Repeat the same six-method inference-time frozen-state comparison, with both budgets completed unconditionally. No training, new dataset capture, simulator rollout, closed-loop SR, camera routing, dynamic Action-Q selection or sparse kernels.

## Source and data

Use a detached experimental worktree at base commit 7faa71108368fbb3b6885649f112af607427a2d4, overlaid with all146 verified files from the existing RoboTwin `head_aware_robotwin_20260929_v1/source_causal_v1` snapshot. Both insertion points of the supplied install_patch.py matched exactly; no force application. ab_select.py is unchanged. Production and prior experiment source stay unchanged. SOURCE_COMPARISON.json, UPSTREAM_SOURCE_MANIFEST.json and INSTALLED_PATCH.diff record provenance.

Reuse the RoboTwin H32 released checkpoint `robotwin_uncond_3cam_384.pt`, SHA256 776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63. Reuse the frozen preprocessed images, proprioception, prompts and initial noise in the existing108-state cohort. Worker verifies source, input archives, checkpoint, stats, text encoder, VAE and tokenizer assets. No local CPU experiment jobs.

For each of12 tasks, the first selected episode supplies3 calibration states:36 in total. The other two selected episodes supply72 confirmation states. Episode indices are real RoboTwin dataset IDs, not literal0/1/2; `episode_rank` identifies the split. All states have appeared in earlier audits: **reused episode holdout**, neither new states nor unseen tasks.

Keep H32 and N10, sigma shift5, identical saved input/noise per state and original eager route. Check sampling noise and timesteps against archived replay, and initial flow/deltas against the first dense replay for every subsequent method. Input image/proprio/prompt/noise hashes and state identities are saved. The native RoboTwin executed prefix is E24; also record E10 for comparison with LIBERO. Actions have14 dimensions, with left/right grippers at6/13. Metrics are normalized model-output differences, not executed or binarized actions.

## Methods and budgets

Full plain eager (`_ab_selector=None`); Random; A_shared; A; B_shared; B. Full selector is a separate null control. A uses current-head K/V cosine diversity, alpha0.5, medoid then max-min greedy. A_shared averages per-head distance matrices within a layer. B uses four frozen per-head Action-Q prototypes against current Video K, averaging prototype-conditioned Video-only softmax scores. B_shared averages scores across same-layer heads. Random seed73519, independent per head/layer; fixed across state replays. No test outputs or current Action Q are used to select tokens.

The prior observed Video count is120. Measure it again from a real dense QKV capture in all30 layers and verify consistency on every selector preparation. If it differs from120, stop for protocol review. The planned budgets are **keep60/120 (50%) and keep30/120 (25%)**, corresponding to LIBERO's keep49/98 (50%) and approximately keep25/98 (25.51%). These are matched video retention fractions, not identical absolute token counts.

All32 Action Q positions and all32 Action K/V tokens remain. Complete full Video prefill before selection. Select once per observation per method, use the same indices through all10 denoising steps, intersect the original attention mask, use a fresh selector each replay, and clear hooks in finally. Full retains152 mixed keys; keep60 retains92; keep30 retains62. These counts are not wall-clock speedup measurements. Compile stays off.

## RoboTwin-specific calibration

Calibrate on dense eager inference only, with selectorNone and post-norm/post-RoPE Q collector attached. Fixed seed3407, four positions per call, reservoir256 per layer. Verify360 calls and seen>0 in all30 layers. Fit exactly4 per-head prototypes with10 deterministic k-means iterations using the supplied implementation. Save prototype file, metadata, calibration identities and SHA before any confirmation inference. Do not use LIBERO prototypes or tune parameters on confirmation errors.

## Controls and outputs

Keep the original numerical gates: full selector/plain eager, collector/plain eager and archived-eager reference H32 RMSE<=1e-5; maximum action error over E24<=1e-4 (also covers E10). Compare real QKV compact attention with dense masking of the same selected indices at layers0/15/29 for all6 selector modes and both budgets. FP32 atol=rtol=1e-5; BF16 relativeL2<=0.02 and max_abs<=0.25. Record actual differences. Fail on missing Q, unexpected shapes, changed Action KV, bypassed masks, changed within-replay selections, NaN/Inf or null deviations. No tolerance adjustment after observing errors.

Record H32 RMSE, H32 combined-gripper max error, E10/E24 RMSE and max_abs, E10/E24 combined and separate left/right gripper max_abs, and left/right arm RMSE. Every CSV row includes method, task, episode/rank, state, frame, retention, selection count and selected-index tensor hash. Save prediction/reference/indices NPZ per row. Log normalized action abs>1 and gripper abs>=1 separately as range diagnostics, including Full; these do not alone prove physical saturation.

summary.json includes method/task mean, median, P90 and worst; paired A-B, A-A_shared, B-B_shared, A/B-Random and A/B-Full differences. Bootstrap2000 task-group samples, seed20261010, conditional on the12 reused tasks; no IID-state confidence claim. selection_cost.csv separates selection, gather/mask/layout and attention with CUDA synchronization after warmup on the first confirmation state in each budget. Diagnostic only, no production speedup claim.

Save PROTOCOL.md, SOURCE_MANIFEST.json, config, input and sampling hashes, prototype and metadata, calibration/confirmation IDs, runtime shapes, real QKV, null controls, frozen_action_errors.csv, summary.json, selection_cost.csv, FAILURES.md, REPORT.md, progress and completion markers. The supplied six synthetic CPU unit tests execute on SCO; they are implementation checks, not real RoboTwin evidence.

## Execution bound

One SCO GPU worker, Spot,4-hour timeout, no automatic retries. 36 calibration states plus72 confirmation states for each of two budgets, six methods,864 final rows; at most1058 model calls including null/timing repeats. Both budgets run completely regardless of the pruning errors. Any failed implementation control stops the run and records the failure.
