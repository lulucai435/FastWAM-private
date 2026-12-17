# Recovery submission authorization

The user explicitly replied “授权提交” after reviewing the exact prepared
one-GPU SPOT recovery request. This authorizes one submission of
`fastwam-future-kv-specificity-recovery-0925-v1` as specified in
`SUBMISSION_PLAN.json` and `AUTHORIZATION_REQUEST.md`.

Scope: 36 missing frozen initial states and 12 existing-state equality controls;
no environment rerun, no training, no additional episodes. Pool
`computing-cluster-01e`, one worker / one GPU, SPOT, NORMAL priority, 3600-second
launcher timeout plus 30-second kill grace, zero automatic retries. Both approved
AFS mounts `/data` and `/share` must be preserved.

Frozen harness content SHA256:
`6dab568ad985441366b321e41a595a7a23395ed9f918184fcc1e4409ad6f17e3`.
Manifest file SHA256:
`e7c72e6287e8ae9560aff2db54b2b6677cd2dbb02f5a8df7cb93f7707d8ac7fb`.

No pool change, larger run, automatic resubmission or relaxed equality gate is
authorized. The previous blocker is resolved by this explicit message, not by an
automatic goal continuation.
