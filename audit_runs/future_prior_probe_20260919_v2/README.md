# v2: same-mode frozen-reference verification

**Submitted** after explicit user approval (`授权提交 v2`): job `pt-ev928uta`,
created 2026-09-19 15:50:38 +08:00. Initial describe verified STARTING with a
Pending worker and the exact planned command, resources, AFS mount, and zero
automatic retries. See `submission.json` and `AUTHORIZATION.md` for the record.
**Final: SUCCEEDED, with both eager/compiled implementation checks passed.**
The worker ran 17:10:25–17:21:02 +08:00 on 2026-09-19 (10m37s), on a verified
NVIDIA H100 80GB HBM3. See [RESULTS.md](RESULTS.md) for the numerical results,
artifact hashes, independent tensor recheck and scope limitations. Prior v1 job
`pt-b8hsfias` remains FAILED. `PREPARATION_RESULT.json` and
`PLANNED_SUBMISSION.json` retain their historical pre-submission status.

The original Experiment-A Pilot configuration explicitly used compiled action
inference. v1 required its eager run to match this compiled log within RMSE 0.001;
that comparison failed (0.0038479494), while the compiled comparison was exact and
all probe correctness/noninterference checks passed in both modes.

v2 obtains independent eager/compiled actions from the pinned, untouched
Experiment-A source in a separate GPU process, with the same checkpoint, images,
proprio, prompt and Gaussian action noise. Current eager is compared with original
eager; current compiled is compared with original compiled AND the original log.
The cross-mode error is still reported. All original numerical tolerances and
probe invariants are unchanged. No v1 artifact is edited and no passed marker is
manufactured from the v1 partial success.

Exact proposed resource, immutable source hashes, inputs and finite startup command
are recorded in `PLANNED_SUBMISSION.json`: one SPOT GPU worker, at most 1200 seconds
of execution plus a 30-second termination grace, no automatic retries, no rollouts.
The unchanged E16 protocol remains authorized in principle, but its collection must
not start from this preparation note or from the v1 FAILED result.

Full Experiment B is still outstanding. E16 collection and analysis code in the
snapshot has CPU structural/numerical/synthetic-artifact tests, not real E16 results.
