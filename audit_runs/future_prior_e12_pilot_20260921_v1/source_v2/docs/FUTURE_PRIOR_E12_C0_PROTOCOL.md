# Experiment C0: E12 Causal Partial-Future Reliability Audit

Status: implementation in preparation; no E12 GPU run or scientific result yet.
Experiment B artifacts and frozen sources must remain unchanged.

## Fixed protocol

Use released Full Fast-WAM, H32/N10/shift5/seed42, compiled action inference,
CPU action-noise convention, original checkpoint and observation preprocessing,
binarized gripper, no action ensemble, and 30 initialization wait steps.
Change only the execution interval to E12. Record all 36 fixed episodes:
four suites (LIBERO-10/Goal/Object/Spatial), task IDs 0/1/2, initial states 0/1/2.
Retain failures; do not replace or extend them. A separate pilot is not pooled
into the 36-episode result. No probe residual affects an executed action.

At each plan reuse the already computed Video K/V and text context. Run the
unchanged E16 native-slot1 sigma1 probe with fixed CPU seeds 0/1/2/3.
Each prediction is epsilon minus predicted velocity, with BF16 input noise and
float32 subtraction. No additional observation prefill, Action-DiT call, text
embedding, or action RNG change is allowed. Preserve measured per-plan traces.

Save lossless dual-camera uint8 frames at offsets 0/4/8/12. Check exact 12-step
replanning gaps, next-observation equality, and executed Full-action prefixes.
Keep terminal plans and count their probe costs, but omit terminal plans without
a subsequent replan from transition analysis. Store explicit termination reasons.

## Decoder indexing and causality gate

Decode [z0, predicted z1] using the existing untiled causal Video-VAE. Instrument
the real decoder on released weights: slot0 must emit one frame, slot1 four.
Verify that decoding slot0 alone gives the same first frame, perturbing slot1
does not change that frame but does change the future, and replay resets caches.
The training cadence maps decoded indices 0/1/2/3/4 to offsets 0/4/8/12/16.
Primary code exports only indices 1/2/3. No realized +16 image, complete future
GT latent, interpolated latent, or old E16 residual enters primary C0 analysis.
The full predicted slot was generated at time t; decoding it does not consume
any future realized image, even though it predicts a four-frame block.

## Representations (fixed before seeing results)

- RGB: float [0,1], 224x224 per camera, horizontally concatenated into
  [3,224,448]. Real frames use bilinear antialiased resize, align_corners=False.
  Clamp resized values to [0,1] to remove floating-point roundoff at the bounds.
  Predicted RGB uses the existing decoder clamp to [-1,1], mapped to [0,1].
  No fitting, registration, learned correction, or predicted uint8 quantization.
- Features: the released frozen Fast-WAM VAE encoder, used independently on
  each aligned predicted/realized RGB frame with identical conversion to [-1,1].
  Extract its scaled mean latent [48,14,28]. Clear temporal history via the
  existing encode API on every call. This is a policy-input representation,
  not an assertion that the VAE is a semantic/task-optimal feature extractor.

Both representations use RMSE (L2 divided by sqrt(number of elements)). Log
R4, R8, R12 and R4_12=(R4+R8+R12)/3 for every seed. M4 averages scalar residuals,
never predicted RGB or latent tensors first. Both R12 and R4_12 are primary
temporal signals; report both representations and all four timestamps without
post hoc selection. Report seed0 separately, all individual-seed correlations,
pairwise seed Spearman, seed0 vs M4, and within-transition seed variation.

At t+12, labels are normalized-action-space RMSE between previous [12:16] and
current [0:4] (K4), and previous [12:32] versus current [0:20] (full20).
Reliability is fixed at K4<0.1; classification score is -R. These are agreement
labels relative to Full Fast-WAM, not physical safety guarantees.

## Statistics and controls

For every representation/signal, report pooled, per-task, and task-demeaned
Spearman against K4; also report full20 correlation, reliable-class fraction,
AUROC and non-interpolated AP. Demean original values within task, then rank.
Do not fit a classifier, reverse score direction, or tune thresholds.

Drift compares each realized offset with the initial observation using the same
RGB/feature representation and same temporal aggregation. Also retain the E16-
style cached policy observation-latent endpoint drift for a descriptive control.
Report task-and-matching-drift partial rank correlations as descriptive only.

Use 32 fixed global and 32 within-task bijective derangements, i!=j. Recompute
distances between prediction_i and realized_j at the same timestamp and retain
the source label e_i. Pairwise distance matrices may amortize this computation;
never substitute a shuffle of already-computed residual scalars. Preserve every
mapping and control result. Adjacent transitions are dependent; do not interpret
these controls as iid significance tests. Report suite/task sample imbalance.

Generate four temporal scatter plots for each representation and per-task
panels for both R12 and R4_12, with task legends. Review temporal usefulness
without enforcing R4<R8<R12. Report the matched E12 success numerator/denominator,
failed IDs, and task breakdown; this is not an E-sweep or evidence of speedup.

## Required evidence and gates

1. CPU tests: unchanged E16 defaults; explicit E12 opt-in; exact E12 collection;
   +16 rejection; action-prefix and endpoint rejection; decoder structural indexing;
   frozen per-frame preprocessing symmetry; scalar averaging; labels and controls.
2. Authorized one-GPU pilot: immutable source/assets; actual GPU inventory;
   released-weight decoder gate; complete episode; all four probe seeds; source
   binding; zero intervention; full RGB/feature analysis, controls and plots.
3. Separately authorized full collection: fixed 36 episodes; same source as
   passed pilot; independent output root; zero automatic retries by default.
4. Independent recheck of raw plans, labels, decoded RGB/features, statistics,
   source/artifact hashes, all outputs, and visual inspection of plots.
5. English final report with requirements mapped to evidence, complete costs
   (DiT NFE, VAE decode/encode calls, measured runtime), heterogeneity/causality
   caveats, and explicit absence of adaptive prior/sigma/N interventions.

GPU submission requires approval of the exact resource target. CPU preparation
does not authorize a billable job. No direct prior reuse, prior-conditioned
action execution, warm-start, adaptive sigma/N, learned predictor, or speedup
claim is part of C0.
