# E16 pilot submission authorization

On 2026-09-19 the user explicitly approved: “授权提交原池单卡 SPOT pilot”.
This follows the exact pilot proposal in `PLANNED_SUBMISSION.json`.

Scope: create one `fastwam-future-prior-e16-pilot-0919-v1` ACP attempt using
profile `loop`, workspace `share-space-01e`, resource pool
`computing-cluster-01e-02`, worker spec `N6lS.Iu.I10.1`, one worker / one GPU,
SPOT / NORMAL. Execution timeout 3600 seconds, termination grace 30 seconds,
zero automatic retries, no automatic full submission.

Experiment: `libero_10/task0`, initial state 0, one complete episode,
H32/E16/N10 Full policy, four fixed observational Video probe seeds. Collect
real transitions and aligned causal-VAE targets, then run the frozen analysis.
Do not change actions in response to residuals. Do not resample failures.

Immutable source: `source/`, 204 files, content SHA-256
`b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7`.
Output: `/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1`.
Image, assets, AFS mount and complete command are pinned in the plan.

The authorization does not include another attempt after a terminal failure,
additional episodes, a full 12-task run, reserved quota or increased resources.
Prepared plan/test records remain unchanged as historical pre-submission records.
