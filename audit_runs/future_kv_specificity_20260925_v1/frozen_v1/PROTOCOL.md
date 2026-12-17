# Future-KV specificity audit — fixed protocol

Use all 372 adjacent E16 transitions in the existing frozen historical cohort
(36 episodes, 12 tasks, four suites). Retain failed episodes. No environment
rerun, classifier, threshold fitting, layer search, or new winner selection.

## Fixed scores

Layer 19 (zero-based), V, all 98 x 3072 entries, native production joint caches.
`D(x,y) = ||x-y||_2 / max(||y||_2, 1e-12)`, computed in float64 from lossless
BF16 values. All scores have the same next-current denominator.

- A: future1(t) versus current(t+16).
- B: current(t) versus current(t+16).
- C: future1(j) versus current(t+16), with a different source episode in the
  SAME task. Every donor must be a nonterminal source of a recorded transition.

A and C average four scalar distances from future-noise seeds 71–74, not the
four KV tensors. B uses current seed71, whose invariance to these four future
noise seeds was previously checked.

## Wrong-pair randomization

Use 64 fixed assignment seeds 1000–1063, NumPy default_rng. For each target,
uniformly sample one donor transition among all transitions of the same task
from a different episode. Sampling is with replacement across targets, NOT a
bijective permutation. This guarantees cross-episode wrong pairs even when
episode lengths make a cross-episode permutation impossible. Every target has
eligible donors; otherwise fail rather than weaken the rule. Use the same donor
for all four noise seeds of a target. Donor identities are saved for every draw.

Report mean and sample SD (ddof=1) of the 64 separate metric evaluations. These
SDs describe randomization variation, not uncertainty across independent data.
Do not report metrics of the averaged C score as the primary wrong-pair result.

## Metrics and comparisons

Preserve original float32 action residual labels: K4 old[16:20] vs new[:4],
full16 old[16:32] vs new[:16], all seven normalized dimensions. Reliable is
strict K4 < 0.1. Use positive distance for stale, negative distance for reliable.
Report K4/full16 Spearman, raw within-task demeaning followed by Spearman,
reliable and stale AUROC/AP, and per-task K4 sign counts. Single-class AUROC/AP
are NA. Reuse previously independently checked metric definitions, and verify
the new outputs with the separate independent implementation.

Compare A minus B and A minus each C assignment on the SAME transitions.
Report C metric ranges/quantiles as randomization descriptors, not formal
p-values. Interpret pooled, task-demeaned, full16, classification, and per-task
results together. PASS means consistent material superiority to both controls;
PARTIAL means mixed evidence or advantage over only one control; FAIL means the
controls largely match/exceed A, undermining specificity. This is a descriptive
scientific verdict, not a prespecified statistical significance test. Publish
the actual effect sizes so the judgment is auditable. The prior selection of
layer19 on this cohort remains an in-sample limitation even though it is fixed
for this audit. Do not infer causal specificity or deployment safety.

## Missing-cache recovery and merge gate

The old extractor only archived current caches for has_previous states. Thus
36 episode-initial current(t) caches are missing; B has only 336 complete pairs
before recovery. Never silently drop these 36 transitions from the main audit.

Prepare a separately authorized, finite, one-GPU SPOT job to replay only these
36 frozen observations plus one existing noninitial control state per task
(12 controls). Use the same pinned production source, checkpoint, preprocessing,
BF16 compiled path and three-slot shape; future seed71. No environment calls.
Export all 30 layers of current K/V losslessly for the missing states. For every
replayed state require exact equality to archived future1 seed71, action,
conditioning and image/proprio hashes; require original saved latent and action
sampling metadata equality. For all 12 controls additionally require exact
equality of the whole current cache. Any mismatch blocks the merge; do not
relax tolerances or replace prior caches silently.

CPU A/C and explicitly labeled 336-pair diagnostics may be prepared before
recovery, but no full-cohort specificity verdict or completion marker is valid
until B has all 372 pairs and recovery/collection evidence is verified.
