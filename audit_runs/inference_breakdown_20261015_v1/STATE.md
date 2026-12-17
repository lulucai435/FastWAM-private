# Inference breakdown task state

User requested 2026-10-15: analyze where time is spent in one inference. Scope is real RoboTwin H32/N10 eager Full and B_shared keep60/30, including original and optimized selector versions, using the existing twelve reused frozen states. No new SR/closed-loop evaluation in this task.

Prepared isolated snapshot, original model source/config and cached_selector.py verified byte-identical to b_shared_perf_20261013_v2 manifest. Local work only source reads/edits, AST parsing, hashes and submission metadata; all numerical execution, profiling, tests and aggregation run on SCO.

Submitted pt-zl02ktwf on computing_cluster_01e_02, profile loop, workspace share-space-01e. One GPU / 22 CPU / 230 GiB, Spot, retry 0, finite 1800 s worker. Both /data and /share PV_AFS mounts and exact command/spec verified in SUBMISSION_A1.json. Unique attempt a1; no duplicate profiling task. As last checked after submission, STARTING with replicas 0, no worker log yet; not a successful execution claim. Existing lightweight monitor_ab_pilot assigned read-only bounded monitoring.

Protocol: 180 uninstrumented synchronized wall timings; 120 coarse CUDA-event timings; 15 detailed CPU/CUDA profiler calls (first three real states x five methods), with exclusive device-time attribution and trace-total consistency check. Validate numerical equivalence and all 300 mixed-SDPA calls per profiled inference. Outputs expected under attempts/a1: REPORT.md, SUMMARY.json, LATENCY.csv, COARSE.csv, DETAIL.json, OPERATORS.csv, RUNTIME_SHAPES.json, gzipped Chrome traces, NUMERICAL_CHECKS.json, COMPLETE.json or FAILURE.json.

Code-level finding (not timing conclusion): context is unchanged across 10 denoising steps, while action_expert.prepare recomputes text_embedding and each of 30 cross-attention blocks recomputes context K/V projections every step. These operations, self-attention QKV/O projections, MLP, RoPE/norm/gates and Video prefill are outside the pruned mixed-SDPA matrix multiplications. Profiler records them separately. Cannot yet state their percentages or claim any optimization speedup.

Older full SR goal remains incomplete/blocked; this profiling request does not complete it. Read-only workspace list today shows its last three handles pt-bgkfz4jo / pt-mavq2d75 / pt-zhqdru5b terminal FAILED; no new SR retries performed during this task, no current SR progress claim.

## 2026-10-15 16:17 +08 — user-requested simultaneous second partition

User explicitly requested also submitting to computing_cluster_01e while retaining the existing 01e_02 task. Read-only list confirmed only pt-zl02ktwf existed for this profiling experiment; it remained STARTING with zero allocated replicas. Submitted pt-ek50so5c on computing_cluster_01e with identical sealed code/config, GPU specification, image, mounts, Spot/retry0 and 1800 s bound. Only attempt argument differs: a2_01e, writing exclusively to attempts/a2_01e. Original pt-zl02ktwf/a1 remains queued on computing_cluster_01e_02; no cancellation or shared output writer.

SUBMISSION_A2_01E.json verifies the resolved pool, one GPU/22 CPU/230 GiB, both PV_AFS mounts and exact startup command. New job STARTING with replicas0 at verification; neither allocation nor profiling success is claimed. Existing lightweight monitor_ab_pilot reassigned read-only monitoring of both handles and their distinct attempts. Compare methods within each worker/run; do not merge cross-GPU timing samples without reporting hardware and run effects.

## Completed real profiling — pt-ek50so5c

Authoritative describe SUCCEEDED, ran 2026-10-15 16:59:38–17:10:37 +08. attempts/a2_01e/COMPLETE.json confirms180 uninstrumented samples,120 coarse samples,15 profiler calls,159 numerical checks. REPORT.md records maximum absolute action deviation0. GPU NVIDIA H10080GB HBM3, UUID GPU-c489e4d9-8fb6-96be-022a-9c70aec9fe78, driver580.95.05, torch2.7.1+cu128. All statistics generated on SCO; local review only read these outputs.

Uninstrumented mean model-call latency ms: Full305.457, legacy60334.739, cached60313.188, legacy30334.103, cached30315.549. Coarse separate event instrumented Full wall313.224: Action-DiT252.219 (~80.5%), video prefill27.589 (~8.8%), text17.763 (~5.7%), VAE5.517 (~1.8%); remaining10.136ms includes video/proprio prepare, scheduler and unassigned wall. Do not combine these coarse values with305.457 as an exact partition because instrumentation changes latency.

Exclusive GPU mixed-SDPA sums across all300 calls per inference, mean of3 prespecified states: Full5.110ms, cached604.711ms, cached304.563ms. Thus real mixed-SDPA GPU work saves only~0.40/~0.55ms (~7.8%/~10.7%), despite QK/AV nominal FLOPs reductions39.5%/59.2%. SDPA category includes internal mask operations; it is not solely QK/AV. Real Full state3 operator evidence:300 aten::_efficient_attention_forward calls3.571ms, mask fill0.572ms/where0.984ms; actual backend efficient-attention, not inferred from wrapper name flash_attention.

Other Full Action GPU categories: norm/gate/other22.192ms, cross_other12.924ms (operator evidence mostly RMSNorm mean/pow/rsqrt/mul and casts), self QKV5.264ms, self O2.354ms, cross Q/O4.088ms, cross K/V3.564ms, cross SDPA5.604ms, MLP5.050ms, RoPE4.733ms. Repeated context K/V projection exists but is not the dominant observed GPU category. Prior suspicion of context projections as primary bottleneck is not confirmed. Original selector KV assembly8.409/8.059ms vs cached0.845/0.847ms; cached prepare6.017/5.794ms coarse elapsed (exclusive device1.667/1.478ms).

Full profiled device sum96.111ms and profiled GPU first-to-last span712.204ms demonstrate profiler itself changes scheduling. DO NOT subtract96.111 from uninstrumented305.457 to claim exact CPU overhead, utilization or recoverable savings. Evidence favors inspecting/fusing normalization/elementwise operations and reducing eager launch overhead, with cross-context caching another bounded candidate; no new implementation or measured speedup for those proposals in this task.

Original alternate pt-zl02ktwf authoritatively SUSPENDED at2026-10-15 17:26:20 +08, replicas0. We did not cancel it and do not infer who/what suspended it. No retry needed for this completed profiling request. Old SR goal remains separate/incomplete.
