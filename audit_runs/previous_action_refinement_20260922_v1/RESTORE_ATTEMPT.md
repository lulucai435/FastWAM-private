# Restore attempt — 2026-09-22

The user withdrew the pool migration and authorized restoring `pt-utxdoafo` in
its original pool, `computing-cluster-01e-02`.

The job was confirmed `SUSPENDED`. It had no evaluated episode outputs. Its empty
output directory was preserved at
`/data/ckpt/FastWAM/audits/20260922_previous_action_refinement_v1_stopped_before_eval_1516`.
The pre-stop worker log and status were preserved as
`worker_v1.stopped_before_eval_1516.log` and `JOB_STATUS.stopped_1516.json`.
No results were deleted and no frozen source was modified.

After inspecting the installed start interface, the authorized command was:

```text
sco --profile loop acp jobs start pt-utxdoafo --workspace-name share-space-01e
```

The platform rejected it with HTTP 400, reason `wsImmutableJobEnabled`:
“Current workspace does not support restarting training jobs or modifying job priority”.
A subsequent read-only describe confirmed that the job remains `SUSPENDED`.

No replacement job has been created. Restoring execution requires a new job
identity with the same original-pool resource and experiment configuration;
direction is requested before taking that alternative.
