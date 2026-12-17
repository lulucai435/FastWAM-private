# Diagnostic job authorization

On 2026-09-25, the user explicitly replied “授权” to the diagnostic submission request.

Authorized scope: one attempt in computing-cluster-01e, one N6lS.Iu.I10.1 worker / one GPU, SPOT quota, NORMAL priority, no retries, and a 3,600-second execution timeout plus termination grace. Mount both /data and /share as specified in SUBMISSION_PLAN.json.

Run the frozen diagnostic harness on two existing control states in four sequential isolated processes. Do not rerun the environment, train a model, relax comparison tolerances, merge recovered data, or automatically resubmit a failed job.

CPU preflight and shell syntax checks passed immediately before submission. The exact display-name duplicate check returned no existing jobs.
