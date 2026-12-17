# 20-episode amendment: RoboTwin priority

User amendment on 2026-10-11: evaluate 20 episodes per task/condition; prioritize RoboTwin. LIBERO GPU execution is deferred.

RoboTwin: 50 tasks × clean/randomized × episode IDs 0–19 × Full / B_shared_50 / B_shared_25 = 6,000 episodes. Each method has 2,000 episodes. Run Full first, then the two B_shared budgets (60 and 30 retained video tokens respectively). H=32, N=10, E=24 and all model, prototype, selector, action-mask and scene/noise pairing settings remain unchanged from the frozen parent protocol.

Reuse completed IDs 0–19 regardless of success. Copy and hash their episode records and plans into this isolated output; preserve every original artifact, including extra episodes. Copy canonical pairing metadata so all methods replay the same admitted scenes. Do not copy old 100-episode task summaries. Original videos remain at the absolute paths recorded in the reused rows.

The parent EXECUTION_MANIFEST records frozen policy provenance. TRIAL_BUDGET.json and ORCHESTRATION_MANIFEST.json record this sample-count and launcher amendment. Before inference, require SCO preparation/tests, unchanged source hashes, and the parent's real preflight, smoke, and resume evidence.

Queue the same resumable RoboTwin workload in computing_cluster_01e and computing_cluster_01e_02. A shared filesystem lock permits only one writer; a duplicate-allocation exit is not experiment completion. Each GPU attempt is bounded to four hours.

CPU unit tests only validate orchestration/reporting; they are not real SR results. Missing episodes remain missing. Do not claim pruning quality or speedup from these checks or partial Full-only results.
