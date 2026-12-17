# KV replay diagnosis status

Job `pt-wiebllrm` SUCCEEDED at 2026-09-25 20:10:30 +08:00. Runtime was 26 minutes, with zero retries.

The resolved pool, single-GPU request, SPOT quota, NORMAL priority, image, frozen launcher, both AFS mounts, and zero-retry policy match the authorized plan. The launcher enforces a one-hour execution timeout with a 30-second termination grace.

Actual hardware was NVIDIA H100 80GB HBM3. All four cases completed; CPU artifact verification passed for 28 tensor files and all compiler archives. Actual completed cost was 560 Action-DiT evaluations.

See RESULTS.md and COLLECTED_RESULTS.json. Input/noise mismatch is excluded for these diagnostic cases. Both upstream KV variation and a separate compiled Action-DiT path difference are observed. The final action-head padding choice differs across processes; the exact upstream operator cause is unresolved. No fix or recovery merge was performed.

The job compares recovery versus historical call order in two fresh-process replicates each, preserving action and layer-wise KV differences before drawing conclusions. It performs no environment steps and does not merge recovery data.
