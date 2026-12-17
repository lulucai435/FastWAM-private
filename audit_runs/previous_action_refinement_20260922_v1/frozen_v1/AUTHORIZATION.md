# Authorization — 2026-09-22

The user replied “授权” to the pending two-part request, authorizing:

- One original-pool single-GPU SPOT job in `share-space-01e`, pool
  `computing-cluster-01e-02`, spec `N6lS.Iu.I10.1`, maximum execution 14,400 s,
  NORMAL priority, zero automatic retries, with the image and AFS mount in
  `PLANNED_SUBMISSION.json`.
- Exactly three new methods × 36 matched full closed-loop episodes (108 total).
- Offline inference-only replay of the existing baseline's 558 saved observations
  to obtain a synchronized measured planning-time denominator. This is a new
  timing measurement of recorded inputs, not recovered historical timestamps.

No baseline environment rerun, no N10 teacher query on new policy states after
bootstrap, no future-video probe, no extra policy/sigma sweep, no training, and
no automatically submitted replacement job are authorized by this request.
