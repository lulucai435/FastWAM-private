# B_shared cache optimization, isolated performance experiment

User explicitly requested optimization and measured savings on 2026-10-13. Existing SR workers, selector, inputs and outputs remain untouched. The experiment uses copied frozen RoboTwin src/configs, plus a new selector subclass. No training, recalibration, compiled inference or custom kernels.

Preserve the original per-head prototype scores and shared indices. After complete Video prefill, gather selected Video KV once per layer into reusable buffers with all32 Action slots. Cache original-mask intersection once per layer. Each of10 denoising steps updates only Action KV. Clear/rebuild all caches every observation. Original per-head mask shape/layout is deliberately preserved to isolate cache reuse.

Five methods: Full selector-null; original B_shared keep60/keep30; cached B_shared keep60/keep30. H32/N10, BF16 eager, fixed checkpoint/stats/prototypes, same real saved inputs/prompt/proprio/noise. Select one early episode_rank1 state per original12 tasks before timing; these are reused frozen states, not new/task-heldout data. No success-rate tuning.

Before timing: verify source/assets/input hashes; full-null consistency; actual QKV shapes for all30layers; selected indices equal; original and restricted masks equal; all32 Action KV updated; real attention outputs equal; actions equal on12states/two budgets; observationA/B/A cache reset. Numerical gates: RMSE<=1e-5, max_abs<=1e-4. Fail loudly and do not publish speed results if a gate fails.

One SCO GPU only. Three warmup inferences per method, then six repetitions per state/method with deterministic randomized interleaving. CUDA sync around wall clock; total includes selector creation/preparation and full Video prefill. All variants omit rollout audit wrappers equally. Raw latency CSV includes state/repetition/order. Separate three-state CUDA-event diagnostics split Action-DiT and preparation (selection plus cache build for optimized). Primary totals contain no added event hooks. Hardware/version/source/config/inputs and action errors saved. Report mean/median/P90 and relative latency reduction against Full and original B_shared; a negative value means slowdown. This is model-call latency, not environment steps, upstream image preprocessing or guaranteed production throughput.

Source is copied from the frozen SR experimental snapshot; no production or currently-running SR source is edited. The manifest records hashes for both the copy and corresponding frozen source files. CPU/test/model execution occurs on SCO only.
