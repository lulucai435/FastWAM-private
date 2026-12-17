# Offline replay v2 authorization

The user explicitly replied with authorization to the v2 request. Scope: exactly
one `fastwam-heldout-task-replay-0926-v2` job on computing-cluster-01e, profile
loop / workspace share-space-01e, spec N6lS.Iu.I10.1, one worker / one GPU,
SPOT / NORMAL, four-hour timeout plus30s grace, zero retries, and both /data
and /share AFS mounts. Image and frozen command are recorded in
SUBMISSION_PLAN_REPLAY_V2.json.

Only offline feature extraction and analysis on the existing84 episodes are
authorized. No rollout rerun, scientific-protocol change, duplicate attempt,
automatic resubmission or stop of an unrelated job is authorized.
