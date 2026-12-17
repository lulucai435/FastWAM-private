# Blocked audit: exact-target GPU authorization required

The same authorization boundary has persisted for three consecutive goal turns:

1. Prepared and tested the extraction/analysis harness, froze the exact target,
   and requested submission approval.
2. Added and tested an independent CPU collector; rechecked the unchanged
   authorization boundary and requested approval again.
3. Reread the objective and inspected the current plan, tests and output paths.
   No explicit approval for this new GPU run has arrived.

The first two turns made preparation progress. This third turn revalidates the
blocker; it is not a verified wait on a live job. No job handle exists for this run.

Current evidence:

- SUBMISSION_PLAN.json: `authorized=false`; exact target remains unchanged.
- No AUTHORIZATION.md or SUBMISSION_RESULT.json.
- No raw output directory, EXTRACTION_COMPLETE.json or ANALYSIS_COMPLETE.json.
- Frozen harness tests: 26 passed; tiny-model tests: 19 passed; independent
  collector tests: 18 passed. XML records show zero failures and errors.

Completion remains unproven: real future/current K/V extraction, full tensor
recheck, actual layer/task/seed statistics, best-layer identification and the
final scientific report all require the new extraction. Existing historical
action labels and synthetic tests cannot establish the requested KV result.
There is no remaining necessary CPU preparation that removes this boundary.

Under loop-cluster-operations, a new billable submission requires explicit
exact-target approval. Generic automatic goal continuations do not grant it.
Do not submit, change the resource scope, fabricate results or mark complete.

To unblock, authorize the existing plan: computing-cluster-01e, one
N6lS.Iu.I10.1 SPOT worker, maximum 3 hours, zero retries, /data and /share AFS
mounts, approximately 62.58 GiB of saved KV payload. No environment rerun or
classifier training. Display name fastwam-future-kv-reliability-0925-v1.
