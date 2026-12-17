# RoboTwin inference time breakdown

Real frozen inputs, H100 allocation recorded in worker.log, BF16 eager H32/N10. Twelve reused states, three warmup calls/method and three timed repetitions/state/method. Model-call scope excludes upstream camera preprocessing, simulator, and cold model loading. All five methods share the same input/prompt/proprio/noise. Original SR source is unchanged.

## Uninstrumented wall latency

| Method | Mean ms | Median ms | P90 ms |
|---|---:|---:|---:|
|Full|305.457|305.283|306.914|
|legacy60|334.739|334.404|337.364|
|cached60|313.188|312.882|315.520|
|legacy30|334.103|333.447|337.058|
|cached30|315.549|315.271|318.300|

## Coarse stage CUDA elapsed times

12 states x 2 repetitions/method. Coarse event ranges include any host launch gaps within a range. They are diagnostic elapsed times, not isolated GPU kernel times. Last row is unassigned wall time, not measured CPU-only time.

| Stage (ms/inference) | Full | legacy60 | cached60 | legacy30 | cached30 |
|---|---:|---:|---:|---:|---:|
|wall_ms|313.224|340.035|322.223|345.807|324.923|
|image_vae|5.517|5.455|5.405|5.396|5.440|
|text_encoder|17.763|17.651|17.864|17.392|17.529|
|proprio|0.113|0.113|0.112|0.113|0.112|
|video_prepare|0.560|0.570|0.559|0.564|0.561|
|video_prefill|27.589|25.700|25.193|26.955|26.361|
|selection_prepare|0.000|4.287|6.017|4.503|5.794|
|action_dit|252.219|276.683|257.044|281.272|259.601|
|scheduler|0.409|0.408|0.416|0.412|0.413|
|unassigned_wall_ms|9.054|9.168|9.613|9.201|9.113|

## Exclusive GPU operator time

Three prespecified real states/method. Exclusive device times assigned to innermost ranges, checked against Chrome GPU kernel/memcpy/memset totals (<2% discrepancy). These kernel sums exclude GPU idle/launch gaps and must not be added to the coarse table. Profiler changes scheduling and adds host overhead; its wall span is not normal inference latency.

| Category (ms/inference) | Full | legacy60 | cached60 | legacy30 | cached30 |
|---|---:|---:|---:|---:|---:|
|action.cross_kv_projection|3.564|3.597|3.588|3.568|3.564|
|action.cross_other|12.924|12.935|12.959|12.943|12.952|
|action.cross_qo_projection|4.088|4.096|4.094|4.070|4.065|
|action.cross_sdpa|5.604|5.598|5.600|5.600|5.616|
|action.kv_assembly|1.859|8.409|0.845|8.059|0.847|
|action.mixed_sdpa|5.110|4.675|4.711|4.460|4.563|
|action.mlp|5.050|5.065|5.066|5.060|5.015|
|action.norm_gate_other|22.192|22.162|22.252|22.155|22.091|
|action.post|0.080|0.079|0.081|0.080|0.080|
|action.prepare|0.569|0.569|0.573|0.567|0.573|
|action.rope|4.733|4.731|4.740|4.733|4.735|
|action.self_output_projection|2.354|2.337|2.361|2.303|2.330|
|action.self_qkv_projection|5.264|5.253|5.302|5.243|5.242|
|image_vae|3.696|3.643|3.679|3.664|3.716|
|other.mixed_sdpa|0.053|0.053|0.053|0.053|0.053|
|outside_ranges|0.010|0.011|0.011|0.011|0.012|
|proprio|0.009|0.008|0.009|0.009|0.009|
|scheduler|0.047|0.045|0.046|0.046|0.046|
|selection_prepare|0.000|1.389|1.667|1.252|1.478|
|text_encoder|7.781|7.791|7.781|7.783|7.779|
|video.cross_kv_projection|0.671|0.670|0.671|0.673|0.670|
|video.cross_other|1.343|1.347|1.346|1.348|1.342|
|video.cross_qo_projection|0.725|0.727|0.722|0.726|0.727|
|video.cross_sdpa|0.592|0.593|0.592|0.591|0.591|
|video.mixed_sdpa|0.400|0.401|0.400|0.401|0.399|
|video.mlp|2.332|2.333|2.331|2.326|2.332|
|video.norm_gate_other|2.990|2.998|2.997|2.993|2.993|
|video.rope|0.575|0.573|0.570|0.573|0.573|
|video.self_output_projection|0.340|0.341|0.340|0.339|0.340|
|video.self_qkv_projection|1.015|1.020|1.019|1.015|1.016|
|video_prepare|0.149|0.149|0.149|0.150|0.149|

The pruned part is action.mixed_sdpa, including SDPA-internal mask handling. action.kv_assembly covers selector gather/copy/layout work outside SDPA; Full includes KV concatenation. Context cross-attention projections and MLP are not reduced by Video KV pruning. Exact GPU kernel names and full runtime shapes are in DETAIL.json and RUNTIME_SHAPES.json.

Numerical checks passed: 159; maximum action absolute deviation 0.0. Frozen equivalence does not replace closed-loop SR.
