# Independent method scheduling amendment

User requested all current methods submitted on 2026-10-11. Scope remains RoboTwin, Full / B_shared_50 / B_shared_25, 50 tasks × two conditions × 20 episodes per method, total6,000. LIBERO deferred. Earlier Random/A_shared/A/B pilot methods are not part of the current three-method closed-loop implementation; an optional scope clarification was offered, not inferred as permission to redefine it.

Each method receives two one-GPU queue entries, one per authorized pool. Per-method AFS locks prevent duplicate writers while allowing different methods to run concurrently. Old serial handles pt-2bhsynp7 and pt-id5ykrd0 are deliberately stopped before new launches. Preserve all completed episode records; a partially interrupted episode reruns using its canonical pairing.

Full runs one native task manager at a time, recording both clean and randomized conditions. B_shared workers can start on the four already-ready tasks and follow Full: each task requires all20 canonical scenes in both conditions before launch. This depends only on saved initialization, not success or action output. Existing evaluators enforce exact initial camera/proprio/actor agreement and retained action tokens. B workers wait with an explicit log message when Full has not yet recorded a task's scenes. The four-hour worker bound also applies to dependency waits; no unbounded job.

Original trials20 launch/source manifests stay unchanged. MANIFEST.json records this scheduling-only addendum, CHECKS_PASSED.json records SCO-only unit checks and actual available canonical groups. Workers verify both the parent preparation and this addendum, plus original model hashes/preflight/smoke/resume evidence. Native manager task summary files are retained per attempt/task; authoritative full-scope aggregation remains per-episode records, not the last manager invocation summary.

SCO CPU check pt-ep1k18j3 passed3 scheduling tests and found real ready task groups adjust_bottle, beat_block_hammer, blocks_ranking_rgb, blocks_ranking_size. These checks are not SR evidence. No model, selector, checkpoint, prototypes, H32/N10/E24, budget, or scene admission changes.
