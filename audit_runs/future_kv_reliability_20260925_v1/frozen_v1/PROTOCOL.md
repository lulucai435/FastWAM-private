# Future-KV reliability audit

Status: preparation, not a result. No classifier training or environment rerun.

## Frozen cohort and label

Reuse the historical E16 Full-N10 cohort from `20260919_future_prior_e16_full_v1`,
not the September 25 policy-sanity trajectories. It contains 36 episodes across
12 tasks/four suites, 408 planning states and 372 consecutive E16 transitions.
All failed episodes remain included; 36 terminal plans have no next planning state.
The saved lossless cameras, normalized proprio, instruction and action chunks
are available. Every original file/hash and adjacent frame endpoint is checked.

Keep the existing float32 normalized-action residual definition unchanged:
K4 RMSE compares old[16:20] with new[0:4]; full16 compares old[16:32] with
new[0:16], over all seven dimensions. Reliable iff K4 RMSE < 0.1 (strict).
Labels come from actions actually planned along the original Full-policy
trajectories, not replacement actions from this offline extraction.

## Representation and extraction

Use the frozen production joint implementation from
`../one_pass_future_kv_20260924_v1/source_v1`, content SHA256
`ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3`.
Same checkpoint, production BF16 compiled path; emulate_precision_casts=False.
Each call uses [current, noise1, noise2], first_frame_causal, current timestep 0,
future timestep 1000, native temporal slots 0/1/2. Action consumes only current KV.
Export future slot1 at t and current slot0 at the adjacent t+16 planning state.
The reference is current KV from the **joint** shape, avoiding a single-slot vs
three-slot numerical-path confound. This does not turn the historical trajectory
into a joint-policy trajectory.

Use fixed CPU Gaussian future-noise seeds **71,72,73,74** on the SAME saved state;
each seed controls both future slots. Slot1 can attend slot2, so this tests total
future-noise dependence. Save full K and V for all 30 layers, 98 spatial tokens,
3072 channels, losslessly as BF16 tensors. No mean-pooling in the primary audit.
Current KV is saved once (seed71), with equality checked across other seeds.
No old extra-probe, video decoder, simulator steps, or model training is needed.

Run the unchanged infer_action path (N10/H32/shift5/action seed42), including its
Action forward calls, for faithful cache export. These newly computed actions
are diagnostic only; they never replace historical residual labels. Terminal
states need only seed71; nonterminal states need all four. Thus 1,524 measured
joint prefills and 15,240 Action NFE, plus three warmup calls (30 Action NFE).
Persist current tensors only when a previous plan exists and future tensors only
when a next plan exists: 372*(1+4) K/V bundles, about 62.6 GiB of tensor payload.

## Scores and descriptive statistics

For each layer and K/V separately, flatten the token/channel axes:

- L2 = ||future - current_next||_2 (Euclidean, not RMS).
- Relative L2 = L2 / max(||current_next||_2, 1e-12).
- Cosine distance = 1 - dot(future,current_next)/(||future||*||current_next||).

Distances are computed in float64 from saved BF16 tensors. Zero-norm cosine is
undefined and must not silently become zero. K retains its native post-RoPE
positions: slot1 vs slot0 is intentionally not de-rotated. The gap therefore
mixes content, noise/timestep, position and conditioning differences. V is
reported separately; neither is automatically a clean future prediction error.

Report all 30*2*3=180 candidates, for each seed and the mean of four scalar
distances (not mean KV): K4 and full16 Spearman, task-demeaned Spearman, reliable
AUROC/AP using score=-distance, and stale AUROC/AP using score=+distance. Subtract
raw within-task means before ranking. Task is (suite,task), not episode. Report
per-task metrics and positive/negative/zero/undefined rho counts. Undefined
constant correlations and single-class classification are null with reasons.
AP is tie-aware average precision; its reference is class prevalence.

Select the exploratory best candidate by highest mean4 K4 task-demeaned rho,
then reliable AUROC, then lexical candidate name. Do not choose score sign or
noise seed from results. Publish the full table, not only the winner; selection
over 180 candidates is in-sample and not independent evidence of generalization.

For every candidate report per-transition cross-seed score standard deviation,
relative variability, pairwise seed rank correlations, ranges of seed rho/AUROC,
and mean4 metrics. Compare agreement between disjoint two-seed averages
({71,72} vs {73,74}, and the other two partitions) against individual seed-pair
agreement. Also report each seed vs the mean of the other three; shared-seed
correlation with mean4 alone is not proof that averaging improves stability.

Observations are dependent transitions nested in 36 episodes. No iid significance,
classifier, deployed threshold, SR improvement or safety claim. The score requires
the realized next planning state at t+16 and is unavailable at t. The action-tail
label is a proxy for agreement with fresh planning, not actual tail-execution safety.

## Completion gates

1. Verify full input census, E16 adjacency, unchanged residual labels and provenance.
2. CPU tests of distances, labels, tied ranking, undefined cases, task demeaning,
   seed grouping, no cross-episode pair and missing/duplicate coverage rejection.
3. Freeze harness; obtain exact-target authorization for one finite SPOT GPU job
   with /data and /share mounts, no automatic retry, unique output directory.
4. Verify real hardware, compiled path, call/mask/KV shapes, seed invariance,
   lossless tensor round trips, all 372 pairs and all 180 candidates/seeds.
5. Independently recheck artifacts and statistics; deliver English Markdown,
   complete per-layer/task/seed tables, best candidate and qualified main answer.

The audit is not complete until real extraction and final analysis pass these gates.
