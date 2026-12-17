# Replacement attempt authorization — 2026-09-22

The user explicitly authorized a new identical task after the platform rejected
restart of `pt-utxdoafo` with `wsImmutableJobEnabled`. The pool migration was
withdrawn. This replacement stays in `computing-cluster-01e-02`, workspace
`share-space-01e`, profile `loop`, spec `N6lS.Iu.I10.1`: one SPOT GPU, NORMAL
priority, 14,400-second execution limit, zero automatic retries.

Reuse the unchanged `../frozen_v1` harness and all recorded inputs. Its SHA256 is
`a04f83947a895cf79e093a5624816e27d8e3151e141c40bcd26be4bff51ffe20`.
The protected model/evaluator source SHA256 remains
`c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`.

Only the display name, output directory and worker log change for this attempt.
The launcher otherwise matches the original frozen launcher byte-for-byte.
Output: `/data/ckpt/FastWAM/audits/20260922_previous_action_refinement_v2`.
Log: `../worker_v2.log`. The old attempt and archived empty output/log remain intact.

Scope remains three methods × 36 matched full episodes, plus inference-only
replay of the old baseline's 558 saved observations. No baseline environment
rerun, no additional method, no future probe and no post-bootstrap teacher on
new policy states. This authorization covers one replacement submission only.
