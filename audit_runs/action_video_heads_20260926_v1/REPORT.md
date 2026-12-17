# Fast-WAM Action–Video head functional audit

**Stable functional head specialization: PARTIAL.** Distinct attention patterns persist for selected heads, with task-consistent camera-ablation contrasts in the eager diagnostic. The broad hypothesis that within-head variation is much smaller than between-head variation is not supported uniformly across states. Most individual intervention effects are smaller than the measured eager/compiled discrepancy; the evidence does not establish equally strong specialization in production numerics.

Job `pt-u1xqij30` succeeded on an H100 80GB. Coverage: 108 frozen states from 12 tasks in four LIBERO suites, 36 episodes; first/middle/last plan per episode, including unsuccessful episodes. One saved noise realization per state, H32/N10. No environment reruns or training. All layer/head identifiers below are **zero-based**.

Profiling uses a separate eager replay of the frozen current-observation action path. During each action layer, it recomputes FP32 `softmax(QKᵀ/√128)` from post-normalization/post-RoPE Q and concatenated K, applies the original mask, and returns the original SDPA output. Production sources and compiled graphs are unchanged. Runtime checks enforce one current video frame and exactly `[KV_video_current, KV_action]`. Text/proprio cross-attention is not profiled. See [implementation](frozen_v1/core.py) and [protocol](PROTOCOL.md).

Runtime dimensions: **30 layers × 24 heads = 720 pairs**, head dimension 128; Action-DiT hidden dimension 1024, attention projection width 3072. Each query attends 98 video tokens (7×14, two 7×7 camera regions) plus 32 action tokens. Every archive contains `[10 steps, 30 layers, 24 heads, 32 positions, 23 descriptors]`, including video/action mass, camera mass/fraction, entropy/peak, camera-local centers/dispersion and quadrant masses. Camera 0 is `image`; camera 1 is `wrist_image`. Token regions do not imply camera-exclusive receptive fields.

Numerical controls: all 108 observer actions equal plain eager actions exactly, and all 108 compiled actions equal saved baseline actions exactly. All 144 isolated-head sham actions also equal eager baselines exactly. Compiled repeats have recorded zero drift (the separate repeat arrays were not archived). **Eager versus compiled H32 RMSE: median 0.003779, maximum 0.017907; maximum absolute difference 0.260742.** First-4 RMSE median/max: 0.003758/0.005927. Thus the attention and intervention findings below describe the eager diagnostic; that distinction is material.

Representative patterns, averaged across states, steps and action positions:

| Pair | Video mass | Camera 0 fraction of video attention | Normalized video entropy |
|---|---:|---:|---:|
| L17/H18 | 0.0552 | 0.7284 | 0.8094 |
| L17/H14 | 0.9991 | 0.3368 | 0.3772 |
| L6/H20 | 1.0000 | 0.0128 | 0.2361 |
| L6/H11 | 0.9970 | 0.9603 | 0.4117 |
| L29/H8 | 0.7708 | 0.9588 | 0.0419 |
| L29/H11 | 0.6590 | 0.5972 | 0.9840 |

L17/H18 versus H14 separates low versus near-total video attention. L6/H20 versus H11 separates the two camera regions. L29/H8 versus H11 separates concentrated versus diffuse conditional attention. These are descriptive patterns, not semantic head labels. For L29/H8, 8.69% of queries have video mass ≤1e−30; excluding them still gives low entropy (0.04435 versus the reported 0.04188). Conditional statistics on negligible mass should not be overinterpreted.

Position dependence is visible without erasing the distinctions: L17/H18 video mass ranges 0.0093–0.1358 across the 32 position means, versus 0.9925–1.0000 for H14. Across position means, camera-0 fractions remain 0.0048–0.0251 for L6/H20 and 0.9306–0.9872 for H11. Entropy stays 0.0268–0.0654 for L29/H8 versus 0.9802–0.9873 for H11. [Figure: steps, positions and interventions](results_v1/head_audit_summary.png); [spatial maps](results_v1/head_spatial_maps.png). PDF versions accompany both figures.

All-head stability is the ratio of mean within-head condition variance to mean between-head variance. The latter is computed **within each layer** before averaging variance terms across layers; this is not an average of per-layer ratios. Ratios of task/episode means benefit from averaging; the unaveraged state-step row is the stricter comparison. Spearman ranks compare each condition with the remaining conditions within its layer; no IID p-values are claimed.

| Conditions | Intra/inter: video mass | Camera fraction | Entropy | Median rank ρ: video / camera / entropy |
|---|---:|---:|---:|---|
| Task means | 0.079 | 0.210 | 0.064 | 0.965 / 0.899 / 0.963 |
| Episode means | 0.099 | 0.268 | 0.088 | 0.960 / 0.891 / 0.956 |
| State means | 0.443 | 0.873 | 0.300 | 0.884 / 0.772 / 0.904 |
| Step means | 0.018 | 0.005 | 0.002 | 0.990 / 0.997 / 0.997 |
| State × step | 0.469 | 0.883 | 0.304 | 0.859 / 0.772 / 0.903 |

A balanced nested decomposition confirms this is not just an artifact of comparing step means: step variation within a fixed state contributes intra/inter ratios 0.026/0.010/0.0038 (video/camera/entropy), whereas state variation within an episode contributes 0.345/0.604/0.212. State dependence is the main limitation to a universal stability claim.

On episode 0, the prespecified rule selected the largest-gap eligible within-layer pair for video mass, camera fraction and entropy. The exact pairs then passed the same gates in episodes 1–2: gaps 0.945/0.952/0.943, layer-level intra/inter ratios 0.111/0.225/0.135, and extreme-quartile retention 99.58%/100%/100%. These are exploratory thresholds, not significance tests; validation holds out episodes, not tasks.

Functional interventions act on one selected head at its layer for all ten denoising steps, keeping all action KV. Each head has 24 states from episode 2 (first/last plan across all 12 tasks) × four conditions: sham, block video, block camera 0, block camera 1. Other heads retain their original attention outputs. The table uses normalized seven-channel actions relative to full **eager** inference; medians pool the 24 states. “Max Δ” is the worst absolute difference across states/positions/channels for the all-video intervention.

| Pair | H32 RMSE: block video | Block cam 0 | Block cam 1 | First-4 RMSE: block video | Max Δ: block video |
|---|---:|---:|---:|---:|---:|
| L17/H18 | 0.001776 | 0.001829 | 0.001731 | 0.001714 | 0.035156 |
| L17/H14 | 0.002109 | 0.001830 | 0.001881 | 0.002026 | 0.089844 |
| L6/H20 | 0.002053 | 0.001736 | 0.002172 | 0.002063 | 0.459961 |
| L6/H11 | 0.002129 | 0.002000 | 0.001747 | 0.002172 | 0.101562 |
| L29/H8 | 0.004378 | 0.002588 | 0.000000 | 0.003902 | 0.023438 |
| L29/H11 | 0.005560 | 0.002209 | 0.002005 | 0.005807 | 0.039062 |

The strongest specific contrast is camera-dependent: for L6/H20, blocking camera 1 has greater H32 RMSE than blocking camera 0 in 23/24 states and all 12 task means; L6/H11 reverses that direction in 20/24 states and all 12 task means. L29/H8 is also more affected by camera 0 in all 24 states. Blocking all video affects L17/H14 more than H18 in 22/24 states and all 12 task means, but the paired median difference is only 0.000349. L29/H11 has greater all-video sensitivity than H8 in 22/24 states and all 12 task means (paired median difference 0.001540).

Effect sizes require restraint: all-video RMSE exceeds the same-state eager/compiled discrepancy in 0/24, 1/24, 2/24, 2/24, 15/24 and 20/24 states, respectively, in table order. The largest individual change (0.459961, L6/H20) is the gripper channel at zero-based action position 8 in one `libero_spatial/task1/episode2` state; its first-4 RMSE is small. It is not representative of the median effect. Zero sham drift controls head isolation, but removing keys can still change kernel arithmetic and normalization; it is not a matched key-count numerical control.

**Verdict: PARTIAL.** Stable behavioral specialization exists for a subset of heads, and matched camera ablations provide local functional evidence in eager inference. The stronger global claim is unsupported: head behavior varies substantially across states, attention mass is not proportional to action impact, and most effects are small relative to the eager/compiled discrepancy. No semantic role, closed-loop success benefit, or pruning conclusion is established.

Independent review checked every archive/hash, shape, mass partition, saved baseline, schedule, selected-pair gate and all 576 action-error calculations. FP64 recomputation reproduced the reported moments; maximum FP32/FP64 aggregate difference was 8.81e−6 (standard-deviation difference 5.49e−6), and the final review uses FP64 values. Raw Q/K tensors were not archived, so attention arithmetic/route are supported by the frozen implementation and tests rather than a second offline Q/K reconstruction. Complete evidence: [independent review](results_v1/INDEPENDENT_REVIEW.json), [nested/representative summaries](results_v1/SCIENTIFIC_SUMMARY.json), [per-task intervention metrics](results_v1/intervention_task_metrics.csv), and the 108 raw state archives.
