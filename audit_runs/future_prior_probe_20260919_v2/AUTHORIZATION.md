# v2 submission authorization

The user explicitly replied `授权提交 v2` after the proposal for one new
single-state GPU implementation-validation job: one SPOT GPU worker, a
1200-second execution limit plus 30-second termination grace, and no automatic
retries. This authorizes exactly `PLANNED_SUBMISSION.json` in this directory.

Target: profile `loop`, workspace `share-space-01e`, pool
`computing-cluster-01e-02`, worker specification `N6lS.Iu.I10.1`, one worker,
NORMAL priority. Use the pinned v2 source snapshot, original staged input,
released model assets, independent frozen Experiment-A reference source, image,
and AFS mount from the plan. Output must be a new directory at
`/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v2`.

The prior v1 FAILED result remains unchanged. The same-mode reference revision
does not loosen numerical thresholds. This job does not run E16 rollouts,
modify policy actions using residuals, or establish Experiment B's scientific
conclusion. No additional attempt or larger rollout job is authorized here.
