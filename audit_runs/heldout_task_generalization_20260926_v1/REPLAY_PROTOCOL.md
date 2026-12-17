# Offline-only recovery after the v1 configuration failure

Job pt-ygmo479i collected all28 tasks / 84 episodes successfully. Its catalog
contains 856 planning states and 772 adjacent E16 transitions. Extraction failed
before model construction or any forward call: saving the standalone-loaded
Hydra config attempted to resolve a training-log `${now:...}` interpolation,
but the standalone process had no `now` resolver. This is a harness bug, not a
CUDA, Spot, action-equivalence or KV-equivalence failure.

The only inference-harness correction pins the top-level training output_dir
to the replay output, alongside the existing EVALUATION.output_dir override.
The saved model and preprocessing subtrees remain exactly equal when resolved.
No layer, feature, metric, sign, seeds, aggregation, threshold, label, checkpoint,
schedule, compile mode or attention mask is changed. No held-out signal values
were produced before this correction.

Reuse the exact completed84 episodes without new environment steps or resampling.
Pin their original catalog, config, runtime, and all episode/plan hashes. Check
all original action-derived labels on CPU. Preserve v1 artifacts and frozen
source unchanged. Use a fresh v2 output directory; never overwrite or append
to the failed attempt.

Run offline features and fixed analysis only: four calls for each of772
nonterminal states, one call for each of84 terminal states, plus three warmups.
Expected measured calls3172, total calls3175, Action-DiT NFE31750. No training.
The original fixed scientific protocol and final review requirements still apply.

Proposed new resource: one01e single-GPU SPOT job, zero retries, four-hour timeout
plus30s grace, original image and both /data and /share mounts. A new explicit
authorization is required; the original one-attempt authorization is exhausted.
