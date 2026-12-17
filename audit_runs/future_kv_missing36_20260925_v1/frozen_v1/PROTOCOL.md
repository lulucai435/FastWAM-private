# Missing episode-initial current KV: targeted supplement

The user requests only the 36 missing episode-initial current caches. This
explicitly supersedes the overlap-control and exact replay acceptance requirements
in the earlier specificity recovery protocol. Do not replay the 12 existing
control states, compare old/new actions, or require old/new KV equality.

Keep the original pinned production model, checkpoint, preprocessing and joint
three-slot first-frame-causal BF16 compiled path. H32, N10, sigma shift5, action
seed42, future noise seed71. Export all 30 layers of current K/V losslessly.
Three compile warmups use the first missing state; they are not overlap controls.
Exactly 36 measured calls plus three warmups: 39 joint prefills / 390 Action-DiT
evaluations. No environment execution, training, classifier or layer selection.

Retain source/checkpoint/input hash checks, state identity, input image/proprio,
sampling metadata, conditioning and latent provenance, structural attention
checks, finite tensor/shape/dtype checks and lossless serialization checks.
Record only completed inference counts. Record graph-count changes without
rejecting a result because a graph was compiled. Action and future-KV numerical
comparisons to old outputs are not performed and must never be marked as passed.

Write to a new output root. Never overwrite historical caches or labels. When
collecting, fill exactly the 36 missing B entries using fixed layer19/V/relative
L2; keep the 336 existing B entries, A, C and action-derived labels unchanged.
Report that these 36 sources were extracted in a separate compiled process
without an overlap-equivalence gate. This provenance caveat is not evidence of a
specific compiler root cause, and is not a reason to restart that diagnostic.

One proposed single-GPU SPOT attempt in computing-cluster-01e, at most 3,600
seconds plus 30 seconds termination grace, no retries; mount both /data and
/share. Obtain explicit resource authorization before submission.
