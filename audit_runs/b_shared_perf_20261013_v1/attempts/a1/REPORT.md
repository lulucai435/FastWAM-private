# Cached B_shared performance

Real RoboTwin frozen inputs; same GPU, eager BF16 H32/N10, unchanged full Video prefill. Twelve reused states, six repetitions/method/state after three warmup calls/method. End-to-end model call includes selector construction/prepare, but excludes upstream environment/image preprocessing. SR audit hooks are absent from every timed variant. These are inference latency measurements, not closed-loop SR or production speedup guarantees.

|Method|Mean ms|Median ms|P90 ms|Latency reduction vs Full|
|---|---:|---:|---:|---:|
|Full|315.16|313.42|319.55|0.00%|
|legacy60|345.09|344.75|351.71|-9.50%|
|cached60|325.11|322.91|329.99|-3.16%|
|legacy30|348.08|344.47|353.34|-10.45%|
|cached30|323.67|322.96|326.78|-2.70%|

Numerical equivalence passed before timing. Raw per-state samples, all-layer real QKV controls, restricted-mask checks, lifecycle checks, GPU metadata, hashes and separate CUDA-event stage diagnostics are saved alongside this report. Negative reductions mean slower.
