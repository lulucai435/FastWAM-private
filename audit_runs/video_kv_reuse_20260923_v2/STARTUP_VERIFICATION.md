# Worker startup verification

Job: pt-v2bvu24z (fastwam-video-kv-reuse-0923-v2).
Submitted 2026-09-23 15:22:48 +08:00; worker started 07:22:58 UTC.
Post-create describe reported RUNNING and verified both PV_AFS mounts, pool,
single GPU worker, SPOT quota, NORMAL priority, zero retries, and v2 command.

The actual worker log reported:

```text
PREFLIGHT PASS: all three frozen manifests and all 36 original episode paths/hashes verified; no path remapping.
0, NVIDIA H100 80GB HBM3, 81559 MiB, GPU-44cc7742-cb1b-935b-642a-61abeffa0372
```

This confirms the missing-storage failure is resolved on the worker and records
the nvidia-smi hardware identity. It does not yet establish completed model
initialization, framework CUDA verification, or any completed audit transition.
The bounded log reader exited with timeout status 124; this terminates only the
local log reader, not the GPU job.

The initial submission.json booleans describe the instant of submission; this
file records the later worker preflight and nvidia-smi observations.
