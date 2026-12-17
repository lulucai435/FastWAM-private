# FastWAM A/B Video-KV pruning pilot — frozen protocol

## Scope and provenance

Inference only on the existing LIBERO frozen replay. No training, simulator rollout, RoboTwin, camera routing, dynamic query selection, Video-DiT prefill changes, compilation or custom sparse kernels. Production source is unchanged.

The detached experimental worktree starts at Git commit `7faa71108368fbb3b6885649f112af607427a2d4`, overlaid with all 213 verified files from `future_prior_e12_pilot_20260921_v1/source_v2`, the source used by the existing LIBERO replay. Its canonical manifest digest is `c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`. The supplied `install_patch.py` matched both insertion points exactly and succeeded without force. `SOURCE_COMPARISON.json` records the differences from today's production source. Supplied `ab_select.py` is unchanged; the harness adds checks around it. SHA-256 manifests identify the executed files, inputs, checkpoint and configuration.

## Fixed replay and split

- H=32 action positions, N=10 denoising steps, E=10 evaluated execution positions, 7 action dimensions. Errors use normalized model actions against fresh plain eager full actions, not binarized gripper or physical execution actions.
- Use the existing checkpoint, processor, observations, normalized proprioception, instruction-formatted prompt, sigma shift 5, scheduler and saved initial action noise. Compare returned noise, initial flow state, timesteps and deltas exactly with the saved replay metadata.
- Episode 0: 36 calibration states from 12 tasks. Episodes 1 and 2: 72 confirmation states from the same 12 tasks. Call this **reused episode holdout**: neither new states nor task holdout.
- Per-state manifests record suite, task, episode, plan index, state ID, observation SHA and noise SHA. Huge pretrained/checkpoint files are hashed on the SCO worker.

## Fixed methods

| Method | Video selection in each layer |
|---|---|
| Full | Untouched eager `_ab_selector=None`, all 98 keys; selector `full` is a separate null check |
| Random | 49 independently sampled keys per head/layer; seed 73519, fixed across observation replays |
| A_shared | Same-layer head-averaged K/V cosine distance, alpha=0.5; medoid start and max-min greedy |
| A | Per-head K/V cosine distance, alpha=0.5; medoid start and max-min greedy |
| B_shared | Head-averaged relevance scores from frozen per-head Action-Q prototypes and current Video K |
| B | Per-head relevance scores from frozen Action-Q prototypes and current Video K |

B averages the Video-only softmax scores of four query prototypes; this is a relevance proxy, not mixed Action/Video attention probability. Selection never receives current Action Q or test action outputs. Shared methods choose identical indices across heads within each layer, not across layers.

All methods complete full Video prefill before selection. Each pruned method selects once per observation replay and retains the same indices through all ten denoising steps. All 32 Action K/V tokens and 32 Action Q positions remain. The original attention mask is intersected with selection. Each replay creates a fresh selector; hooks are cleared in `finally`.

At keep=49, each pruned head retains 81/130 mixed keys (49 Video + 32 Action), not half the total mixed keys. This is a nominal key-query count, not a wall-clock speedup.

## Calibration frozen before confirmation

Attach `QueryPrototypeCollector` only during dense eager inference with `_ab_selector=None`. Collect post-norm/post-RoPE Action Q in every layer during all ten steps of every calibration state. Fixed collector seed 3407, four sampled positions per call, reservoir capacity 256 per layer. Assert 360 calls per layer and `.seen > 0` for all 30 layers. Fit exactly four prototypes per head with ten deterministic k-means iterations using the supplied implementation. Save prototypes, SHA, metadata and calibration identities before any confirmation inference. No prototype count, alpha or threshold tuning on confirmation errors.

## Required numerical and structural gates

1. Plain eager actions must match archived eager actions, collector actions must match plain eager, and `full` selector actions must match plain eager. Predeclared action tolerances: H32 RMSE <= 1e-5 and E10 max_abs <= 1e-4. Archived compiled actions are never the pruning reference. Compilation is off in both resolved config and inference calls.
2. Save real calibration Q/K/V and masks from layers 0, 15 and 29 at the first step. For all six selector modes, compare compact KV with dense SDPA intersecting the exact same selected indices and original mask. FP32 allclose atol=rtol=1e-5; BF16 relative L2 <= 0.02 and max_abs <= 0.25. Report actual deltas. These attention-output tolerances are distinct from the stricter final-action null gate.
3. At every selected attention call verify all Action K/V values, Action mask columns, selected Video mask columns and all query positions. Verify exactly 30 layers x 10 calls and unchanged index hashes. Assert runtime Q [1,32,3072], Video K/V [1,98,3072], 24 heads x 128 dimensions. Fail if shapes differ; never substitute RoboTwin token counts.
4. Record nonfinite values as failures. Report abs(normalized action)>1 and abs(normalized gripper)>=1 counts as range diagnostics; they alone do not prove physical saturation. Include both H32 and E10 gripper max error.
5. Provided synthetic CPU unit tests execute on the SCO worker. They are implementation checks and never evidence of real FastWAM action fidelity.

## Prespecified retention stop rule

First finish all 72 states and six methods at keep=49. Thresholds below are pilot diagnostics in normalized action coordinates, selected before any new A/B result; they are not task-success safety thresholds.

- **Low error** for a method: E10 RMSE P90 <= 0.005, worst E10 RMSE <= 0.01, and worst E10 gripper max_abs <= 0.05. If both A and B satisfy every bound, evaluate one additional budget, keep=25.
- **Large error** for a method: E10 RMSE P90 > 0.02, or worst E10 RMSE > 0.05, or worst E10 gripper max_abs > 0.20. If either A or B exceeds a bound, evaluate one fallback budget, keep=74.
- Otherwise stop after keep=49. Never try more than one secondary budget. Repeat the same six-method paired comparison at the chosen secondary budget, with the already frozen prototypes and parameters.

Secondary retention is adaptively selected on the reused holdout and must be labeled as such. Inspect task tails and gripper spikes; low median error does not establish robust pruning or causal redundancy.

## Artifacts and timing

`frozen_action_errors.csv` stores real per-state errors, identities, selection count and mask hash. `mask_hash` hashes the ordered per-layer selected Video index tensors including shape/dtype, with all-keys indices for Full; original mask preservation is checked separately. `actions_and_masks` stores real predictions, references and indices. `summary.json` contains method/task mean, median, P90, worst and paired contrasts. Bootstrap uses 2,000 resamples of 12 task groups (seed 20261010), conditional on these reused tasks; no IID-state confidence claim.

`selection_cost.csv` measures selection, gather/mask/layout and attention separately using CUDA synchronization after one warmup replay on the first confirmation state per budget. Validation checks are excluded from the explicitly bracketed attention/gather intervals. Measurements remain diagnostic eager Python timings, including synchronization and wrapper overhead, with no production speedup claim.

Additional artifacts: `SOURCE_MANIFEST.json`, resolved config, calibration prototypes and metadata, calibration/confirmation state IDs, runtime shapes, real QKV snapshots and checks, null controls, `FAILURES.md`, `RETENTION_GATE.json`, `REPORT.md`, progress and completion markers. A failed gate stops the job and preserves the traceback; no post-outcome tolerance changes.

## Execution bound

One SCO worker, one GPU, Spot, no platform retries, four-hour worker timeout. All unit tests, prototype fitting, checkpoint hashing, inference, timing and summary computation run on SCO. No local CPU experiment jobs. At most 1,058 model calls including calibration, null controls and timed repeats; primary keep=49 uses 548 calls. A failed attempt must remain identifiable and must not be presented as a completed pilot.
