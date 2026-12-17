# Replacement after SPOT reclamation

The user confirmed that pt-v2bvu24z was reclaimed as SPOT capacity and explicitly
requested resubmission. This authorizes one new attempt with the same configuration:
computing-cluster-01e, one N6lS.Iu.I10.1 worker, SPOT, NORMAL, 14400 seconds,
zero automatic retries, the same pinned image, and both verified /data and /share
AFS mounts. No further automatic replacement is authorized.

The unchanged frozen_v1 scientific harness is reused. Only attempt-specific
launcher, preflight output guard, log, and output paths change from v2 to v3.
All 522 transitions are rerun because the frozen collector has no resume support.
The 56 saved v2 transitions and all historical artifacts remain untouched.
No new environment rollout or scientific parameter change is introduced.

The SPOT reclamation cause is user-confirmed; the CLI itself exposed FAILED
without a termination reason.
