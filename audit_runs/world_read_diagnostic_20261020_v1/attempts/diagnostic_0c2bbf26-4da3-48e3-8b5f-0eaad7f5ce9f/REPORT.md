# Fixed-world read diagnostic

Scope: frozen BF16 FastWAM, RoboTwin H32/N10/sigma shift 5; 36 discovery + 36 held-out episode states.
The same 12 tasks occur in both groups. These inputs were used in earlier research; this is not unseen-task or blind-test evidence.
No training, SR, optimized-kernel latency, or end-to-end speedup is measured.
Fresh-alpha variants recompute the video scores and are oracle diagnostics.
All attention interventions add a reference decomposition delta to the native attention result.
Every diagnostic computes extra work; equal site counts are NOT equal FLOPs or latency.
Whole-layer reuse also skips context attention and FFN, whereas attention-only reuse does not.

## Final action RMSE against the identical native eager trajectory

| Split | Kind | Schedule | Reused component | N | Mean | P90 |
|---|---|---|---|---:|---:|---:|
|discovery|combined|fixed50|action_fresh_alpha|36|0.0132756|0.0183613|
|discovery|combined|fixed50|attention|36|0.0194693|0.0324657|
|discovery|combined|fixed50|layer|36|0.0976129|0.1190280|
|discovery|combined|fixed50|video_fresh_alpha|36|0.0037346|0.0046768|
|discovery|combined|fixed50|video_partition|36|0.0051799|0.0065454|
|discovery|combined|global50|action_fresh_alpha|36|0.0026011|0.0030091|
|discovery|combined|global50|attention|36|0.0025843|0.0031441|
|discovery|combined|global50|layer|36|0.0030530|0.0038212|
|discovery|combined|global50|video_fresh_alpha|36|0.0024548|0.0028408|
|discovery|combined|global50|video_partition|36|0.0024657|0.0029410|
|discovery|single|single_grid|action_fresh_alpha|108|0.0024324|0.0031377|
|discovery|single|single_grid|attention|108|0.0025438|0.0032693|
|discovery|single|single_grid|layer|108|0.0033575|0.0053358|
|discovery|single|single_grid|video_fresh_alpha|108|0.0022737|0.0029793|
|discovery|single|single_grid|video_partition|108|0.0023009|0.0030148|
|heldout_episode|combined|fixed50|action_fresh_alpha|36|0.0143700|0.0180363|
|heldout_episode|combined|fixed50|attention|36|0.0203512|0.0285112|
|heldout_episode|combined|fixed50|layer|36|0.1044828|0.1248809|
|heldout_episode|combined|fixed50|video_fresh_alpha|36|0.0039330|0.0058329|
|heldout_episode|combined|fixed50|video_partition|36|0.0053823|0.0073512|
|heldout_episode|combined|global50|action_fresh_alpha|36|0.0025985|0.0033034|
|heldout_episode|combined|global50|attention|36|0.0026218|0.0035352|
|heldout_episode|combined|global50|layer|36|0.0031863|0.0042262|
|heldout_episode|combined|global50|video_fresh_alpha|36|0.0024382|0.0030119|
|heldout_episode|combined|global50|video_partition|36|0.0025115|0.0032373|

## Adjacent-step relative L2 changes (equal weight per state, layer and pair)

| Split | Component | Mean | Median | P90 |
|---|---|---:|---:|---:|
|discovery|action|0.127905|0.098903|0.259451|
|discovery|action_weighted|0.178002|0.133549|0.371800|
|discovery|ffn_residual|0.140794|0.099211|0.307286|
|discovery|joint|0.097987|0.064112|0.227787|
|discovery|query|0.057586|0.042055|0.118653|
|discovery|residual|0.117276|0.084529|0.245924|
|discovery|video|0.045773|0.032793|0.099192|
|discovery|video_weighted|0.052860|0.036623|0.117021|
|discovery|video_weighted_more_stable_fraction|0.999691|1.000000|1.000000|
|heldout_episode|action|0.128265|0.100317|0.259984|
|heldout_episode|action_weighted|0.179442|0.137423|0.368676|
|heldout_episode|ffn_residual|0.141846|0.099981|0.309845|
|heldout_episode|joint|0.100878|0.066744|0.230055|
|heldout_episode|query|0.058494|0.043061|0.119196|
|heldout_episode|residual|0.118493|0.085526|0.248169|
|heldout_episode|video|0.046956|0.034011|0.100626|
|heldout_episode|video_weighted|0.054044|0.037928|0.116889|
|heldout_episode|video_weighted_more_stable_fraction|0.999383|1.000000|1.000000|

## Interpretation boundaries

- Lower relative drift alone is not causal evidence of greater cache safety. Read it together with single-point interventions.
- Compare video fresh-alpha with video partition to expose dependence on refreshed normalization weights.
- Compare video-only with joint-attention reuse, then compare against whole-layer Global ACS.
- A worse oracle result or an effect confined to discovery inputs is evidence against pursuing this mechanism.
- A favorable result justifies a cheap online predictor and optimized implementation; it does not establish either.
- Single-point grid: steps 3/6/9 × layers 4/14/24; one predeclared discovery state per task, phases balanced.
- All combined schedules are frozen before this study; caches reset for every input.
- Full pair matrices, per-head metrics and individual intervention actions are retained in each state folder.
