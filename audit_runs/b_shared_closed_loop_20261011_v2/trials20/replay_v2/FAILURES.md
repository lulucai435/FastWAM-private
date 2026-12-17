# Outstanding evidence and failures

- Previous four B jobs failed before first completed episode with Language sampling mismatch. Candidate count changed100->20 when reducing episode budget. Replay-v2 restores candidate count from canonical origin and retains strict equality. CPU helper checks passed; actual GPU replay remains to be verified.
- Previous Full duplicate on01e failed at immutable journal conflict; cross-node AFS flock did not exclude concurrent01e/02 writers. New B runs partition tasks across pools and avoid that lock. Full02 remains sole active Full.
- Full click_bell/demo_randomized/0004 trace has6 entries versus3 in immutable journal. Keep out of validated paired/runtime reporting until audited and repaired through an explicit new evaluation; do not silently rewrite its artifacts. FULL_TRACE_AUDIT.json records the exact path. Full video integrity still needs audit.
- CPU validation is not inference quality or real SR evidence. Trial set remains20 per task/condition, Full/B_shared_50/B_shared_25.
