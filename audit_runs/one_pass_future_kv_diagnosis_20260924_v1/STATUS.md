# Compiled KV diagnosis status

Submitted job: `pt-ufdawa4g` on 2026-09-24 at 23:44:49 +08:00.
Observed state: SUCCEEDED. Completed 2026-09-24 at 23:58:58 +08:00.
All diagnostic phases completed. See RESULTS.md for the reviewed findings and
COLLECTION_VERIFIED.json for independent CPU checks of the saved tensors.

Resolved configuration verified: computing-cluster-01e, one worker / one GPU,
SPOT NORMAL, N6lS.Iu.I10.1, both exact /data and /share PV_AFS mounts,
zero automatic retries, and the frozen one-hour launcher.

Production source: unchanged original audit snapshot,
SHA256 `ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3`.
Diagnostic harness: 7 frozen files,
SHA256 `902b2e1f9326375b35471e6c3238770c3a10b6cc70628fa4a63cd297c347b4e4`.

CPU checks: two tests passed (instrumentation eager equivalence and Dynamo
fullgraph capture). CPU CUDA/NVML availability warnings are not GPU test results.
Frozen source/harness checksums and original /share provenance passed preflight.

Expected output: `/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_diagnosis_v1`.
The diagnostic saves direct noise-variant comparisons, 54 intermediate tensors
across the first two blocks, instrumentation-fidelity checks, matched-input
operator tests, full-core diagnostic interventions, and compiler artifacts.
Fixed-shape noise changes leave current KV and actions exactly unchanged in the
tested state. Preserving compiler precision casts removes the current-only/joint
KV gap in all 30 layers, but changes the original baseline. The exact originating
kernel remains unproven because instrumentation changes compiled numerics.
No production fix, new GPU job, rollout, or acceptance-threshold change was made.

The loop-cluster-operations workflow was followed for authorization,
immutable inputs, duplicate prevention and resolved-resource verification.
