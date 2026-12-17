# Completed — PARTIAL finding

Job pt-u1xqij30 succeeded. All108 profiles and576 intervention records were independently verified. See REPORT.md, COMPLETION_AUDIT.md and COMPLETION.json. The prior authorization blocker is resolved; no further resource request remains.

# Action–Video head audit — prepared, GPU execution pending

The scientific objective is not complete. No resource has been submitted for
this audit, no real attention profiles are available, and no YES/PARTIAL/NO
verdict is justified yet.

Preparation made concrete progress on this goal turn:

- Read and preserved the full request in REQUEST.md.
- Built a separate eager diagnostic; no production-source edits.
- Selected and hash-verified108 frozen states across12 tasks /36 episodes,
  including failed episodes. All32 action positions and10 denoising steps will
  be profiled for every runtime layer/head.
- Implemented raw per-position descriptors, spatial maps, within-layer and
  pooled variance summaries, rank stability and discovery/validation selection.
- Implemented conditional video/camera interventions, isolated-head sham
  controls, full-action/first4 RMSE and maximum action difference.
- Froze the harness in frozen_v1. Manifest SHA256:
  5bd26fa69b1ff7fc48525c6b145159c108f936e806c154c7a3fe9bb02fb41b60.
- All9 unit tests passed on the frozen copy; entry-point help and shell syntax
  passed. Model imports, resolved configuration, source and input hashes,
  checkpoint/pretrained asset hashes, synthetic archive-to-report processing,
  and tamper rejection passed. See CPU_VALIDATION.json. These are CPU checks.
- Inspected the installed create-command help, live pool capacity and an
  existing single-GPU job's resource configuration using read-only SCO calls.
  See RESOURCE_INSPECTION.json; no unrelated job was altered.

SUBMISSION_PLAN.json contains the exact proposed create argv. It requests one
SPOT GPU, spec N6lS.Iu.I10.1, pool computing-cluster-01e, workspace
share-space-01e, profile loop, display name fastwam-action-video-heads-0926-v1.
The worker command runs frozen_v1/run.sh with a four-hour timeout plus30s kill
grace and zero automatic retries. Output is results_v1 in this audit directory.
The plan remains authorized=false. The cluster-operations skill requires
explicit authorization before creating this resource. This is the first
resource-authorization gate for the present head-audit objective.

After approval, recheck resource state and uniqueness, submit the pinned plan,
verify resolved mounts/specification, monitor the actual job handle, then
inspect the runtime dimensions, numerics and complete scientific evidence.
The runner writes a report draft, not a final verdict. Independent review must
verify all108 profiles and every conditional intervention, inspect representative
head patterns and cross-task high/low contrasts, and produce the requested
short REPORT.md with all seven requested items and the justified verdict.
Do not mark this goal complete from CPU validation or a submission receipt.

## Authorization audit — second consecutive occurrence

The preceding goal turn made progress by implementing, testing, and freezing
the audit. This automatic continuation re-read the original request and checked
the current plan, output path, submission artifacts, and every frozen harness
hash. No approval message has arrived, the plan still has authorized=false,
and no submission receipt or results directory exists. This is not a verified
wait on a live GPU job. The remaining scientific work requires the previously
requested GPU allocation. No resource was created or altered. The goal remains
active; this is the second occurrence of the same authorization blocker, not
completion and not the three-turn blocked threshold.

## Authorization audit — third consecutive occurrence

The previous continuation made no experimental progress: it revalidated the
same authorization blocker, with no live job handle to wait on. This third
consecutive goal turn again read the original request and inspected current
artifacts. No explicit approval has arrived; authorized=false, no submission
receipt, and no results directory remain. The frozen manifest still matches
both the resource plan and the successful CPU validation record.

The authorized preparation is complete. Actual runtime dimensions, attention
profiles, stability measurements, conditional interventions and the final
scientific report require GPU execution. No remaining independent preparation
can supply those measurements. The goal is therefore blocked on explicit
resource authorization under the cluster-operations skill, not complete.
Approval of the prepared one-SPOT-GPU/four-hour/no-retry plan permits resuming
submission and the full scientific audit. No GPU job was created or stopped.

## Submitted after explicit approval

The user explicitly authorized submission with “提交”. The frozen harness was
rechecked and authorization recorded. The first CLI invocation failed local
parsing because its help synopsis mentioned --restart-times while the installed
Flags section exposes --retry-times. No job existed after that rejection. The
flag was corrected to --retry-times 0, with no workload or retry-policy change.

Job pt-u1xqij30 was then accepted, initially STARTING. Its described configuration
matches the approved pool/specification, one GPU, Spot quota, image, startup
command, both AFS mounts including subdirectories and zone, and zero retries.
See submission.json and JOB_DESCRIBED.json. The authorization blocker is resolved.
Actual worker hardware, GPU preflight and scientific results are still pending;
submission is not completion of the audit.

Worker startup is now observed, not merely scheduled: nvidia-smi reports one
NVIDIA H100 80GB HBM3 (81559 MiB), and PyTorch reports CUDA available.
worker_startup.log records this evidence. The exact job is RUNNING; model
loading, numerical preflight and scientific collection remain pending.
