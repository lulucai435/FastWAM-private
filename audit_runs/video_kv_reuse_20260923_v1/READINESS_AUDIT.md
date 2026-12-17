# Offline Video-KV audit readiness — not completion

Update: the user has now confirmed the interpretation. Runner, provenance checks,
finite launcher and synthetic full-catalog collection test have been added. The
final test evidence is final_cpu_tests.xml; the exact proposed GPU target is
PLANNED_SUBMISSION.json. The older state assessment below is retained as history.

The previous goal turn was progress: verified the complete dataset, implemented
offline KV substitution and obtained nine passing CPU tests. This continuation
is also progress: added the record verifier, statistical analysis and report
renderer, strengthened runtime checks, fixed wrapper signature compatibility,
and passed 31 CPU tests.

The objective remains the full original offline audit on 522 real transitions,
under both prescribed samplers. Preparation does not satisfy that objective.

| Requirement | Current evidence | Still needed |
| --- | --- | --- |
| 558 plans, 36 episodes, 522 E10 transitions, failed episode kept | Hashed original records and observation catalog; 69 failed-episode transitions | Use exactly these identities in the GPU collection and verify complete coverage |
| Only K/V stale; current explicit state, text and noise | Real tiny-DiT substitution tests; direct input signatures and raw sampling validation | Confirm interpretation of implicit proprio in genuine old KV; released-model traces |
| Full N10 and Zero N1 sigma 0.5 only | Fixed SAMPLERS map; noise/equation/schedule/NFE checks | GPU coverage under both methods |
| Same-KV and wrong-KV controls | Real tiny-DiT replay test; prespecified cross-task donors; wrong-effect reporting test | Released-model replay precision and measured wrong-KV effect |
| K4/K10/H32 normalized errors and descriptive fractions | Action-error functions, pure summarizer and report tests | Real paired actions for every transition |
| Three cheap VAE drift metrics | Formula and zero-vector tests; no KV input to latent drift | Released VAE outputs and measured drift latency |
| Pooled, per-task, task-demeaned Spearman | Demeaning-confound test; constant-signal handling; per-task report | Real latent/action samples |
| Layerwise/aggregate oracle KV drift and both relationships | Sufficient-statistic reconstruction, weighted aggregate and correlation/report tests | Released-model per-layer statistics |
| Fresh/reuse synchronized timing, no text cache | Runtime counting and timers; text-reencoding test; compilation/RNG guards | GPU timing, warm-up separation and end-to-end runner checks |
| No environment rollout or policy change | All work is offline and CPU-only so far; no job submitted | Frozen runner must contain no environment execution path |
| Complete English results and interpretation | Renderer covers requested tables and limitations | Actual validated data and evidence-based scientific conclusions |

Pending choices/authority are unchanged: the user has not yet answered the
old-KV/proprio interpretation question, and no exact new GPU resource request has
been approved. Automatic goal continuation is not either approval. No model
run, new rollout or new paid resource is inferred from it.

The goal must remain incomplete until real collection, complete raw verification
and the final scientific report exist. The next scope-dependent step is confirming
the requested interpretation; CPU preparation is not presented as GPU readiness.
