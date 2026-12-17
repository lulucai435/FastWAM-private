# Submission authorization

The user replied **“授权”** to the exact-target request for this audit on
2026-09-25. This authorizes one new finite GPU submission:

- Profile loop, workspace share-space-01e, pool computing-cluster-01e.
- One N6lS.Iu.I10.1 SPOT worker, NORMAL priority, maximum 10,800 seconds,
  zero automatic retries.
- Both approved AFS mounts: /L202500128 at /data and /share-folder at /share.
- Frozen v2 harness and existing production source/checkpoint; replay the 408
  saved E16 states with four future-noise seeds, retaining all 372 transitions.
- Approximately 62.58 GiB lossless KV payload; no environment rerun or training.
- Exact image, command and unique output path are in SUBMISSION_PLAN.json.

The previous authorization blocker is resolved. Any subsequent resubmission,
resource expansion or change of experimental scope requires separate approval.
