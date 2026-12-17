# All-layer pre-Action difficulty extension

Frozen before new layer results. Stage1 l19/V results are already known and
remain explicitly exploratory. Reuse the exact 772 states, 28 tasks, s values,
delta=0.01 prior-guided oracle labels, task identities and five s bins.

Extract current-slot V at all 30 Video-DiT layers, using the original checkpoint,
BF16 compiled Video prefill, first_frame_causal, original image/proprio/prompt,
and seed71 future noise. Return immediately after prefill, before constructing
the action schedule. All Action-DiT entrypoints are forbidden at runtime.
Three prefill warmups plus 772 measured prefills; zero Action-DiT evaluations,
zero environment steps, zero training. Retain all current V tensors (~14 GB)
with hashes. Reuse archived l19 for primary features; fresh l19 differences are
recorded as a diagnostic, not an action/KV equality gate or replacement label.

Exactly the same six Stage1 statistics at each layer: token dispersion, cosine
dispersion, token norm mean/std/CV, centered-Gram participation rank. Float64 CPU
statistics. All layers (0..29) in ascending order and the Stage1 feature order:
180 primary candidates, no post-result family expansion. Old-tail first/second
variation remain optional controls, excluded from primary selection.

Report pooled and raw-task-demeaned Spearman and per-task signs for all candidates.
Fixed candidate leave-one-task-out comparisons are descriptive. Primary learned
comparison uses outer leave-one-task-out; feature/layer selected only by inner
leave-one-task-out macro-task MAE on the outer training tasks. Ridge alpha=1,
train-only scaling, state-weighted fitting, continuous unclipped predictions;
ties use candidate order. Compare s-only, selected c-only, s+selected c. No final
allocator fit. Report nested fold selection frequencies and per-task errors.

Within the original five s bins, retain raw label variance/spread; compare heldout
residual variance and task-mean residual spread, same task cells with >=3 states.
Feature-only tertile plots/tables are descriptive, not evidence of causality or
task invariance. Conclude STRONG/USEFUL/WEAK and YES/PARTIAL/NO with magnitude and
heterogeneity caveats. No environment rerun, action sweep or closed-loop deployment.

Authorized attempt: one worker / one GPU / computing-cluster-01e / SPOT NORMAL,
zero retries, maximum two hours from worker startup. Both /data and /share mounts.
Only this attempt is authorized; failure does not authorize automatic resubmission.
