# Code publication — 2026-09-29

- Repository: https://github.com/lulucai435/FastWAM
- Branch: research/two-stage-sigma-n-audit
- Commit: df5daaf9a30779fcea8f47f88b0e1d50e59ea027
- Base: 7faa71108368fbb3b6885649f112af607427a2d4
- Code entrypoint: experiments/libero/two_stage_sigma_n/README.md
- Isolated publication checkout: /tmp/fastwam-git-mljm0Q/repo

User explicitly requested organizing this research line and pushing a new branch.
The branch includes the reviewed inference/scheduler instrumentation, frozen s/d
definitions, Phase A sweep/analysis/review, Phase B CPU continuation core, portable
offline analysis, 27 passing CPU tests and compact Phase A result tables.
All scientific fields and all 28 mappings exactly match the original 772-state
analysis when rerun through the portable entrypoint. Phase B GPU work is pending.

No private state/action bundles, weights, credentials or cluster submit scripts
were published. No PR or GPU job was created. The original dirty main checkout
and existing model edits were not switched, staged or overwritten; only a new
organized experiment directory was copied back. The full published model revision
is on the remote branch and in the isolated checkout. Original audit snapshots
remain unchanged.
