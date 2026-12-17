# Recovery v1 failure diagnosis

Job `pt-gfoemmuj` is FAILED, 2026-09-25 17:57:10 +08:00, after 7 min 22 s.
Zero retries. The observed failure is an application assertion, not evidence of
a SPOT eviction, mount failure, CUDA initialization failure, or OOM.

After three successful warmups, the first overlap control (`state0001`,
`libero_10/task0/episode0/plan1`) reached line 127 of the frozen recovery script:

```python
assert torch.equal(action, torch.tensor(old['replayed_action'], dtype=action.dtype)), 'Replayed action changed'
```

This requires exact elementwise equality against the previous job's saved
replayed action, NOT equality against the original historical trajectory action.
The saved action is float32 and is reconstructed as the same dtype; there is no
identified dtype-conversion mismatch in this comparison.

## What passed before the failure

- H100 80GB, CUDA initialization, frozen-source/input preflight and warmup.
- Image/proprio hashes; original initial action noise, flow state, timesteps and
  deltas; N10 and start sigma1.
- First-frame-causal prefill and current-only Action-DiT trace checks.
- No post-warmup compilation; CPU/CUDA RNG-state invariance.
- Future seed71 input noise, saved observation latent and conditioning hash.

The two runtime records agree on GPU model, PyTorch 2.7.1+cu128, CUDA 12.8,
compiled BF16, `emulate_precision_casts=False`, checkpoint hash, stats hash, and
production-source hash. Resolved configs differ only in the generated top-level
run directory and the evaluation output directory.

## What is NOT established

Current KV and future1 KV equality checks are AFTER the action assertion, so
neither was reached. This failure does not establish that either KV changed.
The harness exited before recording the newly replayed action or error metrics;
the magnitude and source of the action difference cannot be determined from
the retained artifacts. Do not assume harmless rounding, an attention-mask bug,
noise dependence, or a model/config change.

One visible execution-order difference is that the old extractor processed all
four seeds of state0 before state1; recovery begins with state1 immediately after
the same state0 warmups. Its causal relevance is untested, not a diagnosis.

Only config.yaml and runtime.json were retained. No state record, PROGRESS.json,
current export, or RECOVERY_COMPLETE.json exists. The 36 missing caches remain
missing. The runtime fields `measured_calls=48` and `action_nfe=480` describe the
planned workload written before the loop; they must NOT be interpreted as
completed work for this failed run.

## Next diagnostic step (not yet authorized or implemented)

Preserve the failed snapshot and original equality criterion. A revised finite
diagnostic should record action, current KV and future1 KV differences (including
max/mean absolute error and relative norm, identities and reproducible inputs)
before raising any mismatch. Save the relevant tensors on failure. This can
distinguish an Action-DiT-only difference from a cache difference and measure its
size; any later change to merge criteria needs explicit scientific justification.
No automatic retry, new job, or tolerance relaxation has been performed.
