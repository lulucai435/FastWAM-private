# FastWAM: A / B head-specific Video KV selection (experiment-only)

**Scope:** Training-free action-only inference. Keep Video-DiT prefill **unchanged**. For each observation, use one token mask per `(layer, head)` for all 10 Action-DiT denoising steps. Preserve all Action KV, all action queries, all 30 action blocks and the original attention mask semantics.

**Input:** official `MoT._build_expert_attention_io` outputs `q,k,v` as `[B,S,H*D]` tensors (`q/k` post-norm and post-RoPE; `v` post-projection). The full `video_cache_k/v` lists are built by `prefill_video_cache_tensor`. The model's `forward_action_with_video_cache_tensor` then reads `[video_kv, action_kv]` per layer.

## Methods

* **A (`mode=A`)**: for every layer/head, compute pairwise normalized K and V cosine distances on current Video KV, weighted 0.5/0.5. Select one medoid followed by greedy farthest-first (max-min distance) until `keep` tokens remain. This is a simple *KV diversity* baseline, not an exact ToDRE implementation, not a proof of causal redundancy.
* **B (`mode=B`)**: in **dense** calibration inference, record true Action Q after Q norm and RoPE (same coordinate system as cached video K); reservoir-sample across states, denoising steps and query positions. Fit 4 k-means prototypes per layer/head. For each new observation, score Video K using these historical prototypes; softmax over 98 Video keys **per prototype**, average across 4 prototypes, select `keep` top-scoring video indices per head. **No current Action Q or full Action QK matrix is needed.** It is a relevance proxy, not the real mixed-attention probabilities.
* `A_shared`, `B_shared` select the same token indices across heads **within one layer**, for head-specific vs shared controls. For A_shared, combine *pairwise distance matrices* across heads, **not raw head K/V vectors in incompatible projection coordinates**.
* `random` and `full` are controls.

Why the 0.5 K / 0.5 V weight or 4 prototypes? **Arbitrary prespecified pilot hyperparameters, not optimized outcomes.** Do not tune on test states. The selector never changes Video prefill. It does not implement softmax-mass compensation for removed keys; the predicted actions must be measured, not inferred from cosine similarity.

## Installation (only an experimental copy of user's FastWAM checkout)

```bash
python install_patch.py /path/to/FastWAM
```

The installer fails if its exact upstream inference insertion points differ. It backs up `mot.py` and `fastwam.py` to `*.pre_ab_bak` and puts `ab_select.py` beside them. If the user's worktree has modified the inference path, ask Codex to merge the two hooks manually, preserving its existing numerical-control instrumentation.

The two hooks are:

1. In `FastWAM.infer_action`, after prefill and its optional clone, call `selector.prepare(video_cache_k, video_cache_v)` **once**.
2. In `MoT.forward_action_with_video_cache_tensor`, after computing `q_action/k_action/v_action`, replace only the `flash_attention` invocation with `selector.attend(...)` when a selector is attached. If absent, follow the original unchanged dense attention route. The optional query collector receives `q_action` during **dense** calibration inference only.

### Dense calibration for B

The following code should be plugged into the user's **existing frozen-state replay harness**; it assumes `model` is an initialized FastWAM object and `run_frozen_state(state, compile_action_infer=False)` uses the existing saved initial noise, 10-step scheduler, context and observation.

```python
from fastwam.models.wan22.ab_select import (
    QueryPrototypeCollector, HeadKVSelector, save_prototypes, load_prototypes
)

model.mot._ab_selector = None
collector = QueryPrototypeCollector(num_layers=30, heads=24,
                                    max_samples=256, samples_per_call=4, seed=3407)
model.mot._ab_query_collector = collector
for state in CALIBRATION_STATES:  # NO test state; strict split by task/episode
    run_frozen_state(state, compile_action_infer=False)
model.mot._ab_query_collector = None
prototypes = collector.fit(n_prototypes=4)
save_prototypes('ab_query_prototypes.pt', prototypes, collector)
```

Always verify that the collector receives 30 layer calls per denoising step, and state identities in calibration and testing are disjoint. `post-RoPE` Q must have consistent position conventions across calibration and test; if LIBERO and RoboTwin differ in action horizon, prototype banks must be built separately.

### Intervention comparison for A and B

```python
from fastwam.models.wan22.ab_select import HeadKVSelector, load_prototypes
p,_ = load_prototypes('ab_query_prototypes.pt')
for mode in ['full', 'random', 'A_shared', 'A', 'B_shared', 'B']:
    model.mot._ab_selector = HeadKVSelector(mode=mode, keep=49, num_heads=24,
                                          prototypes=p if mode.startswith('B') else None)
    for state in HELD_OUT_STATES:
        run_frozen_state(state, compile_action_infer=False)
model.mot._ab_selector = None
```

For `full`, `keep` is ignored by the selector (all 98 video keys are used); alternatively leave `_ab_selector=None` for the original eager baseline. The saved dense baseline should use the **same eager numerical path** as the intervention. Do **not** compare pruned eager to the existing compiled baseline as though their difference were solely pruning.

The demonstration only supplies selection and attention hooks. The original state loader, action decoder, scheduler, metrics and archive writer are deliberately not reimplemented: they depend on the user's instrumented replay and checkpoints.

## Pilot protocol

1. **Calibration**: predeclare 36 task/episode-labeled LIBERO frozen states as calibration for B; do not use their action errors for threshold selection. With 3 episodes/task, can use episode 0 calibration and episodes 1/2 for *reused* held-out confirmation. This is an episode-only holdout, **not unseen-task validation**. For new-task claims, hold out tasks as well.
2. **Test**: reuse same 72 frozen episode-1/2 states, initial noise, H=32, N=10, E=10. Audit checkpoint hash + code revision + per-state IDs. These states were already inspected in earlier work; label as *reused* confirmation, not independent external validation.
3. **First ratio**: `keep=49` / `Sv=98` (50% of Video keys per head), equal masks/connection budget across A/B/controls. Every head retains all 32 Action keys; actual total key count per head is 81, versus original 130.
4. **Primary metrics**: per-state H32 action RMSE, executed-prefix E10 RMSE, per-task medians/P90/max, max gripper deviation and task/episode counts; compare to **full eager**, also keep eager-vs-compiled numerical discrepancy as a separate reference.
5. **Diagnostics**: per-head mask Jaccard across observations; B vs A agreement; offline conditional attention mass coverage **only as auxiliary** (needs real Q from held-out dense replay); selection wall time, gather time and SDPA time measured separately. A&B might incur overhead exceeding savings.
6. **If 50% pruning catastrophically changes actions**, try 75% retained (24.5% Video token pruning) before declaring the class unusable; if acceptable try 25% retained. Only after fidelity passes, start paired closed-loop SR. No SR/speed claim from the current package.

## Operational checks

* `python -m unittest -v test_ab_select.py` runs **CPU synthetic math tests only**, verifying full-attention equality and that compact KV attention equals dense masking for selected token indices, with original mask intersection. These do **not** establish any FastWAM fidelity.
* A/B mask selection is done once per observation *after Video-DiT prefill*, reused for all action denoising steps; the `torch.compile` route is intentionally blocked while diagnostic hooks are active.
* `keep=49` is *49 video tokens retained*, not 49% of all attention FLOPs removed. Relative to 98 Video + 32 Action keys, 49 Video removal is **37.69% of QK/V attention key-query interactions only**; it is not a 37.69% overall speedup.
* FP32 score and cosine computations are separate from bf16 attention; effect of dtype, SDPA backend and mask removal on outputs must be measured. The GPU compiled equivalence test has **not** been run here.
* Original `head_aware_acceleration_20260928_v3` notes the target attention kernel was *estimated* at ~4.10% of full-policy latency; that estimate was not a shape-resolved compiled attribution. Do not invest in expensive custom kernels before profiling actual end-to-end cost.

## Current status

Implemented: A/B selectors, per-head and shared controls, calibration collector/k-means prototypes, video-only gather / all-action-KV SDPA, preservation of original attention mask, optional executable insertion hooks, CPU-level numerical tests.

**Not done**: accessing the user's private frozen-state QKV/checkpoints, modifying their actual worktree, GPU integration test, real FastWAM H32/E10 action-error table, RoboTwin tests, paired rollouts, production compiled latency, low-overhead custom kernel.
