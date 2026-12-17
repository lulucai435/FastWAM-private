# Cached B_shared performance

Real RoboTwin frozen inputs; same GPU, eager BF16 H32/N10, unchanged full Video prefill. Twelve reused states, six repetitions/method/state after three warmup calls/method. End-to-end model call includes selector construction/prepare, but excludes upstream environment/image preprocessing. SR audit hooks are absent from every timed variant. These are inference latency measurements, not closed-loop SR or production speedup guarantees.

|Method|Mean ms|Median ms|P90 ms|Latency reduction vs Full|
|---|---:|---:|---:|---:|
|Full|319.66|311.72|346.35|0.00%|
|legacy60|354.08|345.11|399.82|-10.77%|
|cached60|330.78|324.41|362.78|-3.48%|
|legacy30|351.10|346.20|379.30|-9.83%|
|cached30|328.43|321.23|356.98|-2.74%|

Numerical equivalence passed before timing. Raw per-state samples, all-layer real QKV controls, restricted-mask checks, lifecycle checks, GPU metadata, hashes and separate CUDA-event stage diagnostics are saved alongside this report. Negative reductions mean slower.
