# Prior-guided compute sweep — resource plan draft

No new job is authorized or submitted. Schedule choice is still unconfirmed.
This is not a runnable frozen plan. Revalidate the account's capacity and the
installed SCO create interface before requesting final submission approval.

## Intended resource scope

- Existing named profile: `loop`; workspace: `share-space-01e`.
- Pool: `computing-cluster-01e` (display name `computing_cluster_01e`).
- One worker, one GPU, specification `N6lS.Iu.I10.1`; verify actual H100 hardware
  in the worker. SPOT / NORMAL, zero platform retries, fault tolerance disabled.
- Existing image:
  `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`.
- AFS volume `01995896-d54c-7816-90b3-0ce73bce9936`, storage zone `cn-sh-01e`:
  `/L202500128` at `/data`, and `/share-folder` at `/share`. Both are required.
- Proposed unique output:
  `/data/ckpt/FastWAM/audits/20260927_prior_guided_compute_v1`.
- Finite six-hour worker timeout. No automatic resubmission, duplicate job,
  environment rollout, model training or adaptive policy execution.

## Work and cost

772 existing prior-bearing states, 28 tasks, 84 episodes, including failures.
Ten independent candidates N1..10, 55 measured Action-DiT calls/state:
42,460 measured calls. Three fresh-N10 warmups add 30 metadata-counted calls;
expected completed total: 42,490. Prefill and text/VAE overhead are additional.
No measured speedup or precise runtime estimate is claimed before execution.

## Required before submission

1. Confirm actual start_sigma=N/10 and the schedule shift. Recommended shift5
   preserves the original fresh N10 schedule; shift1 also changes N10.
2. Freeze the source and harness into a new immutable package, recording every
   imported source file, original config, input catalog and checkpoint hashes.
   `source_working` must not be submitted directly.
3. Produce a confirmed `RUN_PLAN.json` with source/manifest, input/config hashes,
   assets path, full harness inventory, `schedule_confirmed=true` and sigma_shift.
4. Run CPU tests and static import/shell gates on the frozen package. Inspect
   current resource inventory and show the exact resolved job/command for approval.
5. Obtain explicit user authorization for this new GPU attempt, then submit once
   and verify both resolved AFS mounts, resource count, image and retry settings.

The worker runs `run_compute.sh CONFIRMED_PLAN UNIQUE_OUTPUT`, writes per-state
arrays and complete markers, then performs CPU numerical review. A failed or
reclaimed attempt retains completed state bundles but does not silently resume.
Any subsequent attempt requires an explicit recovery plan and fresh authorization.

## Remaining scientific work after execution

Review actual traces, error curves and task dependence, then write the short
English conclusion with PROMISING / PARTIAL / WEAK. The automatic draft deliberately
does not assign a verdict or declare the overall research goal complete.
