# E16 full submission authorization

On 2026-09-19 the user replied “授权” to the explicit proposal for:
12 tasks × 3 fixed initial states = 36 episodes, original pool, one SPOT GPU,
execution limit four hours plus a 30-second termination grace, no automatic retries.

Authorized target: `fastwam-future-prior-e16-full-0919-v1`, profile `loop`,
workspace `share-space-01e`, pool `computing-cluster-01e-02`, worker spec
`N6lS.Iu.I10.1`, one worker / one GPU / 22 vCPU / 230 GiB, SPOT/NORMAL.
Use exactly the source, image, assets, AFS mount, completed pilot, protocol and
finite command in `PLANNED_SUBMISSION.json`.

The full run includes failures without success-based resampling. It does not
include pilot observations a second time in its statistics. Keep all three
residual metrics and predeclared controls/thresholds unchanged. Do not use R
to alter actions, fit a classifier or adaptive sigma/N, or claim speedup.

Source: the same 204-file snapshot used by the completed pilot, SHA-256
`b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7`.
Output: `/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1`.

This authorization covers one finite full attempt, not additional retries,
increased resources, a changed protocol or follow-up adaptive experiments.
