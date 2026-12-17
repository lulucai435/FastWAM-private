# Additional concurrent attempt — 2026-09-22

The user explicitly requested one additional task in `computing_cluster_01e`.
This is an additional identical experiment, not a migration or replacement.
Keep `pt-1b145rpt` in `computing-cluster-01e-02` untouched.

Target pool resource name: `computing-cluster-01e`, workspace `share-space-01e`,
profile `loop`, region `cn-sh-01`, pool zone `cn-sh-01e`.
Spec `N6lS.Iu.I10.1`: one GPU, 22 CPUs, 230 GiB, SPOT, NORMAL priority,
14,400-second execution limit and zero automatic retries. Use the same versioned
image and AFS mount as v2. No switch to reserved quota is authorized.

Reuse unchanged `../frozen_v1` harness and all recorded inputs. Each job runs the
same three methods × 36 matched episodes and offline inference-only timing of
558 historical baseline observations. These are duplicate matched trials, not
additional independent scientific samples; do not pool results as 72 episodes
per method or select a winner by success rate.

Only the launcher output and log paths change:
`/data/ckpt/FastWAM/audits/20260922_previous_action_refinement_v3` and
`../worker_v3.log`. No shared output writes, policy changes or extra methods.
Pre-submission capacity query showed zero idle SPOT GPUs; queueing is expected.
