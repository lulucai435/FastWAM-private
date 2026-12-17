# Whole-layer recomputation value diagnostic

8 development tasks; 4 tasks excluded from this experiment’s fitting and selection. All inputs are historical research data.
Frozen BF16 FastWAM; H32/N10; 72 states; 48 age-positive single interventions and 18 age-zero reconstruction controls per state.
A: site/step/age. B: A + pre-layer input/query drift + cached residual magnitude. C: B + fixed video-KV statistics and 32-key query probes.
Predictors: three fixed-seed, width-64 random-feature ridge probes per group, identical learned coefficient count and regularization search. Main WAM weights remain frozen.
C_shuffled permutes world features within site/step/age and split. Oracle groups require the current residual and are diagnostic-only.
All feature normalization and predictor fitting use train only; penalty selection uses development-task held-out episodes; models are sealed before collecting held-out-task labels.
Primary target: log RMSE against native final actions. Age-zero controls expose BF16 residual subtract/add reconstruction effects; no subtraction of noise floors is treated as unbiased.

| Split | Group | Log MSE | Spearman | Within-site Spearman | Lowest-half single-error |
|---|---|---:|---:|---:|---:|
|validation|A|0.05827|0.754511679417249|None|0.0024707|
|validation|B|0.03443|0.8617582923022|0.5709986065872404|0.0024706|
|validation|C|0.04059|0.8325057975054345|0.4425742483765396|0.0024755|
|validation|C_shuffled|0.03860|0.8326888520957392|0.4854552110565627|0.0024757|
|validation|oracle_cosine|0.05803|0.7629153377011835|0.01877480822351058|0.0024669|
|validation|oracle_strong|0.04221|0.8346808045578714|0.5262711493823958|0.0024718|
|heldout_tasks|A|0.02099|0.7773485302655936|None|0.0022836|
|heldout_tasks|B|0.01551|0.8268907135937614|0.43868753772103863|0.0022956|
|heldout_tasks|C|0.02258|0.8099593505806267|0.33467402728993356|0.0022979|
|heldout_tasks|C_shuffled|0.02074|0.8093375073297839|0.35639761035816675|0.0022919|
|heldout_tasks|oracle_cosine|0.02117|0.7782860780950998|0.03259999420889085|0.0022839|
|heldout_tasks|oracle_strong|0.01642|0.823634250691256|0.392419043583847|0.0022828|

## Actual combined trajectories

| Split | Policy | N | Mean action RMSE | P90 |
|---|---|---:|---:|---:|
|validation|A|24|0.0088239|0.0111575|
|validation|B|24|0.0171233|0.0328176|
|validation|C|24|0.0155594|0.0322047|
|heldout_tasks|A|24|0.0078920|0.0086539|
|heldout_tasks|B|24|0.0116843|0.0231539|
|heldout_tasks|C|24|0.0115536|0.0230276|

Combined policies decide sequentially using current perturbed-trajectory features, not full-trajectory labels. Each skips exactly three of six candidate layers at steps 3/6/9 (9 of 300 calls). Thresholds are train prediction medians; forced budget decisions are logged.
This small-budget test is not Global50 and is not a speed comparison. Feature/probe/CPU decision overhead is not optimized. No SR or end-to-end speedup is measured.
Lowest-half selection above is an offline ranking diagnostic, not an executable schedule; actual combined results are separate.
Do not infer world-specific benefit from pooled correlation or C outperforming A alone. Inspect C vs B, shuffled controls, per-task outcomes and age-zero effects.
mismatches.json identifies within-site high-similarity/high-error and low-similarity/low-error cases using quartile thresholds learned exclusively from train, with age-zero errors alongside.

Evidence checks (descriptive, not statistical proof):
{
  "validation_C_log_mse_at_least_10pct_better": false,
  "heldout_C_log_mse_at_least_10pct_better": false,
  "heldout_C_beats_shuffled": false,
  "heldout_task_wins": 0
}
