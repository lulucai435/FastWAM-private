# Diagnose exact-replay failure without changing production or merging caches

## Question and evidence boundary

`pt-gfoemmuj` failed on state1 (`libero_10/task0/episode0/plan1`) because the
replayed action was not exactly equal to the successful reliability job's saved
action. Its initial action noise/flow state, schedule, observation latent, image,
proprio and conditioning checks passed. Both current/future KV comparisons came
after the failed action assertion, so no KV mismatch or error magnitude was
established. The failed process saved neither its action nor its new KV.

An older, independently verifiable diagnostic already exhibited exact repeated
joint calls within a process, but a different joint result from a historical
compiled run. That is a hypothesis-generating precedent, NOT proof that the
present failure has the same cause.

## Fixed scope

Two existing frozen states only: state0 for the identical three-call warmup and
logical-prefix control; state1 for diagnosis. Same pinned source/checkpoint,
H32/N10/shift5, BF16 compiled production settings, action seed42 and future
seeds71–74. No environment steps, no classifier, no model patch, no precision
flag intervention, no acceptance-limit change, and no recovery/merge exports.

One proposed single-GPU SPOT job, same image/pool/mounts as pt-gfoemmuj, at most
one hour plus 30 seconds termination grace, zero retries. Explicit authorization
is required before submission.

## Controlled cases

Run four sequential fresh processes, each with a separate fresh compiler cache:
recovery-order r0, historical-order r0, recovery-order r1, historical-order r1.
Replicates use identical numerical seeds; they are fresh-process repeats, not
noise-seed trials. Record compiler/runtime flags and generated sources.

- Recovery order: three state0 warmups, then state1 first/repeat/step-traced,
  then state0 seeds71–74, then state1 again.
- Historical order: three state0 warmups, then state0 seeds71–74, then state1
  first/repeat/step-traced/again.

This restores the prior logical call prefix; it does not claim identical host
allocation/serialization timing to the old process. Within-process comparisons
test repeat stability and prefix effects. Two replicates per order help separate
systematic order effects from run-to-run variation, but are not a statistical
guarantee or proof of a unique compiler kernel cause.

For every measured state1 call, save full current/future1 K/V, action, context,
mask, latent and sampling metadata BEFORE interpreting any numerical mismatch.
Report all 30 layers separately and fixed l19/V, changed-element counts,
max/mean absolute error, RMSE, relative L2, and the first different KV layer.
Compare against the hash-verified old state1 action and caches.

The step-traced call records each Action-DiT input/output at Python boundaries
without changing compiled function outputs. Check its fidelity against the
untraced call; if it changes the output, do not use it as a faithful localization.

Then replay the action loop with (1) new current KV, compiled; (2) old current KV,
compiled; (3) old current KV, eager. Keep action noise, conditioning, masks and
schedule fixed. The new-KV replay must reproduce the corresponding production
action before treating the old-KV swap as an isolating intervention. Eager is a
diagnostic comparator, not a proposed production replacement or an expected
bitwise match to compiled outputs. Record step traces and any new compilations.

Each process: 11 production calls (3 warmups + 8 measured), plus 3 N10 cached
action-loop probes. Four processes: 44 joint prefills, 560 Action-DiT NFE total
(120 warmup + 320 measured production + 120 cached-action probes). Counts must
be recorded as completed, not predeclared actual work after an early failure.

## Interpretation

- New KV exact, action different: inspect Action-DiT path, not future attention.
- New KV different, old-KV swap reproduces old action while the new-KV control
  is faithful: supports upstream cache differences as sufficient to explain it.
- Old-KV swap still differs: cache variation alone is insufficient; inspect the
  action computation and replay fidelity too.
- Stable repeated calls but different fresh-process results: supports a
  compilation/runtime reproducibility issue, not differing Gaussian noise.
- Within-process prefix changes alter output: investigate mutable state or
  graph-buffer lifetime; do not infer harmless rounding.

Exact failure operator attribution remains open unless the new evidence proves
it. Changed generated-code hashes alone do not prove changed arithmetic.
