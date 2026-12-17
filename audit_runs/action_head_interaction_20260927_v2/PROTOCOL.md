# Action-DiT head information-interaction audit v2 — frozen protocol

The request is preserved in REQUEST.md. This audit is read-only with respect to
FastWAM inference. It uses the v1 source, weights, 108 frozen observations and
saved noise. No environment, training, new ablation or production-graph edit.
All layer/head/query indices are zero-based.

## Sources and numeric definitions

The complete v1 `INPUTS.json` manifest is copied byte-for-byte. The model source
is v1's hash-pinned `source_v2`; checkpoint and tokenizer/encoder assets remain
v1's hash-checked assets. For each of 108 states, reuse saved observation,
prompt, normalized proprioception, original float32 noise and N10 sigma schedule.
Assert the returned noise, initial flow state, timesteps and deltas equal saved
values. Use v1's archived **plain eager** action as the main reference.

The observer wraps only `mot.flash_attention` during an eager Action-DiT forward.
The wrapper receives actual post-normalization/post-RoPE Q/K and projected V.
It returns the original SDPA output untouched. It uses the actual 2-D boolean
attention mask, scale `1/sqrt(128)` (confirmed against source), no additive bias,
and the original video-first/action-second token order. Explicit P is FP32 with
TF32 disabled. Source-weighted V products and output projections use FP64
from this fixed FP32 P and actual BF16 V/W, as do aggregates and independent
recomputation; this is recorded as diagnostic arithmetic, not SDPA arithmetic. Restore
all hooks in `finally`; verify CPU/CUDA RNG state is unchanged.

The production source's Q/K/V projection width is 3072 = 24×128, while Action
hidden width is1024. `o.weight` is `[1024,3072]`; reshape as
`[1024,24,128]`. Each head's linear contribution is
`einsum('qd,od->qo',Y_h,W[:,h,:])`; sum all heads, add full `o.bias` once.
Do not distribute the bias or extend the decomposition across residual gating,
cross-attention or the FFN. All output projections below are before those
nonlinear/additive block operations.

`m_v` and `m_a` are separately summed from FP32 P. Keep raw masses and their
visible-token means `m/n`, with per-query mask/counts. Conditional rows are
valid only when source mass **strictly exceeds** `1e-6`; invalid descriptors
are NaN on disk plus an explicit valid mask and are excluded from every mean.
Repeat major summaries using `1e-8` and `1e-4` and report coverage. These are
numerical interpretation cutoffs, not head categories. Camera-local centers
and dispersion additionally require that camera mass exceed `1e-6`.

For action-conditional rows, compute self, non-wrapping distance1–2 neighbor,
earlier/later, normalized mean absolute index distance, and entropy normalized
by `log(n_visible)` (one visible key gives entropy0). For each head/step,
average **valid query rows** to obtain incoming-column distribution, top1 mass,
top1 index and entropy. Store once per matrix with the number of valid rows.
For video rows, retain camera mass/fraction, entropy/peak, centers/dispersion
and each full `[32,98]` matrix. Query-position diversity is the mean base-2 JS
divergence from valid row distributions to their valid-row mean; require at
least two valid rows. Display queries0–3,14–17,28–31 but use all32 in metrics.

From the original joint P, compute `Y_v=P_vV_v`, `Y_a=P_aV_a`, and separately
project each with the head's `W_O`. Per-query Y/C descriptors include source
norms, combined norm, source cosine, video norm share and cancellation ratio.
Cosine requires both component norms>`1e-8`; share/cancellation require
norm-sum>`1e-8`; otherwise store NaN plus validity. No epsilon-generated
interpretations. Output vectors are not causal action contribution shares.

## Fixed numerical gates

Before full collection, replay first episode0 state in each of the four suites.
Every observer action must be **bitwise equal** to plain eager reference.
For probe noises, run and save their own plain eager reference; require bitwise
equality with the observer action. Keep compiled actions only as v1 background.

At every layer during gate calls, verify P finite; each row sum within2e-6;
masked key probability is zero; video+action masses sum within2e-6;
camera masses sum to video mass within2e-6. Decomposition differences:
`max|Yv+Ya-PV|<=1e-4`,
`max|sum_h(Cv+Ca)+bias-full FP32 linear(PV)|<=1e-4`.
The former is per-head; the latter covers head layout and bias once. Separately
record BF16 SDPA versus explicit FP32 output discrepancy; reject nonfinite or
relative RMS>0.05, using `||explicit-SDPA||_F/max(||SDPA||_F,1e-12)`.
Do not demand bitwise FP32-vs-SDPA equality or relax a gate after seeing data.
If a gate fails, stop collection and report the failure.

## Splits, selection, noise and raw verification

Preflight four fixed first episode0 states; then finish episode0 discovery.
Only discovery records may choose at most one high/low same-layer pair per
metric: (1) action self+near, (2) incoming top1 mass, (3) projected video norm
share minus raw video mass. For (1)/(2), each candidate must have action
mass>=0.05 in at least80% of discovery query records; for (3) valid projected
share in at least80%. Mean each state equally, and within it each valid
step/query equally; incoming top1 is averaged per state/step, not repeated per
query. Among eligible same-layer heads choose the maximal mean difference;
ties sort by increasing layer, then low head, then high head. Report no eligible
pair rather than tuning eligibility. Keep all six v1 heads regardless.
Validate fixed pairs on episodes1/2; report direction at state and task level.

For each task's episode2 middle state, retain original noise and add exact
float32 CPU `torch.randn((1,32,7), generator=torch.Generator(device='cpu').manual_seed(seed))`
for seeds101,202,303. Save tensors/hashes, full inference outputs, matched eager
references and unchanged schedules. 108+36=144 diagnostic N10 calls (1440
Action-DiT forwards), plus36 plain-eager probe references and any explicitly
logged preflight/replay calls. Probe noise is not an observation-effect
identification design.

Raw Q/K/V validation set: first episode0 state in each suite, steps0/5/9,
all six v1 heads and six unique random heads drawn uniformly from the remaining
714 with `np.random.default_rng(270927)`, sorted by layer/head. Save original
BF16 Q/K/V, 2-D mask, scale, original BF16 SDPA head output, original BF16
output-projection head slice and full bias, shapes/dtypes/index metadata.
An independent script uses FP64 Q/K/V and linear algebra to recompute P,
Y/C and selected descriptors. It must compare saved query matrices and
within-source/action position metrics, not call the observer's statistic code.

All head matrices P (float32) and core descriptors are written per state,
allowing any representative head's `[32,98]` and `[32,32]` matrices to be
retrieved after selection. Final representative files include original six and
new unique selected pairs; matrices are numerical artifacts, not only PNGs.

## Stability, plots and resource bounds

Separate allocation, within-source connection and output-combination metrics.
Compute task/episode/state/state×step and fixed-state step variation; partition
within-head variance by balanced task→episode→state→step components. Compute
between-head variance inside each layer, then aggregate variance terms before
taking ratios. Report between-head variance `<=1e-12` as undefined, not epsilon
adjusted. Save per-head, per-layer, per-task summaries; query position is
reported separately. Do not use 32 positions,10 steps or720 heads as IID
samples. Compare representative matrices directly, including top1 column
index changes; entropy stability alone is insufficient.

Produce three figure groups: mass vs projected norm/angle/cancellation;
action/action and query/video matrices with correctly ordered RGB and local
camera maps; stability with discovery/validation/noise counterexamples. RGB
uses the evaluator's center-crop/resize followed by horizontal concatenation,
then video VAE and DiT patch grid; token locations are not object labels or
exclusive camera receptive fields.

Single H100-class GPU request through the project's existing named `loop` SCO
profile. Runtime verifies actual hardware. Up to four hours, zero automatic
retries; no training. Estimated saved data: P 144×10×30×24×32×130×4B≈17.3GB
before compression, descriptors/masks ≲5GB, verification tensors ≲1GB;
peak per-state CPU buffer ≲1GB; GPU per-layer P/Y/projected components are
streamed and discarded. Preflight measures actual wall time and peak memory.
Never shrink head/step/state coverage on storage pressure. Result logs record
main144 diagnostic calls, probe36 reference calls, preflight extras, explicit
Q/K/V captures, wall time and GPU peak memory separately.

The whole run is reproducible from a frozen harness manifest. Completion
requires every named output in the request, 144 successful observer calls,
bitwise action gates, independent FP64 reconstruction, and a report answering
all seven research questions with limitations. No semantic or causal head name
and no production-inference equality claim is inferred from these diagnostics.
