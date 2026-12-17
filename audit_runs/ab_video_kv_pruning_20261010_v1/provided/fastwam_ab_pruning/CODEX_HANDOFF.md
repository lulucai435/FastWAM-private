# Codex handoff — FastWAM A/B Video-KV Pruning Pilot

## Goal
Execute only TWO inference-time methods on LIBERO frozen states: (A) head-specific Video K/V diversity selection and (B) offline Action-Q prototype scoring. **No training; no Video-DiT prefill changes; no camera routing; no dynamic query sampling; no RoboTwin, no closed-loop or sparse-kernel optimization in this phase.** Output is real per-state action errors, not synthetic smoke results.

## Inputs provided
Unzip `fastwam_ab_pruning.zip`. Use `ab_select.py`, `install_patch.py`, `test_ab_select.py` and `README.md`. The official code placement was inspected at `src/fastwam/models/wan22/{mot.py,fastwam.py}`. Existing local audit/harness source may differ; before editing, compare exact source and manifests. `install_patch.py` intentionally fails when source insertion points differ — do not force-apply. Use experimental worktree, record source SHA, no production edits.

## Dataset / controlled replay
Use **existing** frozen-state replay harness, checkpoint, configuration and saved noise, H=32, N=10, E=10. Episode 0 (36 states) may be calibration for B. Reuse episodes 1 and 2 (72 states) for confirmation but label as **reused episode holdout**; they are neither new states nor task heldout. Fixed same prompt, proprio, observations, scheduler and initial action noise across methods. Calibrate B on **dense eager inference only** (`model.mot._ab_selector=None`), with `QueryPrototypeCollector` recording **post-norm/post-RoPE** Action Q during all 10 steps. Check collector `.seen` > 0 for every one of the 30 layers and save prototypes plus metadata and calibration identities before testing.

## Methods
- Full eager untouched (`_ab_selector=None`); run full selector `mode='full'` once as null-implementation consistency check.
- Random 49 Video tokens / head / layer (fixed independent seed).
- `A_shared` and `A`: current-head Video K/V cosine diversity, alpha=0.5; medoid start and max-min greedy, 49 retained tokens.
- `B_shared` and `B`: offline 4 per-head Query prototypes, 49 retained tokens, current Video K relevance proxy only. No current Action Q used for selecting B tokens.
- All methods retain all 32 Action K/V tokens and all 32 Action Q positions. Selection occurs only **after complete Video prefill**, once per observation, with identical mask throughout 10 Action denoising steps. Masks cannot use test action outputs.
- Within each method, every head removes 49 of 98 Video keys (same nominal mixed-attention key-query budget); shared selection means same indices across heads *within each layer*.

## Required controls
1. `full` selector vs plain eager full action should agree within the eager numerical tolerance; sham/noop must not be confused with existing eager-vs-compiled difference. Keep compiled inference OFF while modified eager hooks are active.
2. Compact per-head KV attention equals the dense masking of those SAME selected token indices (up to SDPA numeric tolerance); verify on a real collected QKV snapshot, not synthetic alone.
3. Original action attention mask must be intersected, never bypassed. Action K/V must always be preserved. Do not use cached masks from a different observation. Clear selectors and collectors reliably.
4. B prototypes should be saved and hashed **before** held-out testing; do not choose `n_prototypes` or alpha by looking at the held-out action errors.
5. Record runtime shapes for all layers; do not assume RoboTwin video token count or change its code in this phase.

## Output files
- `PROTOCOL.md`, `SOURCE_MANIFEST.json` (checkpoint SHA, code SHA, config, task/state identifiers, noise hash, split)
- `calibration_query_prototypes.pt` + metadata and calibration state ID manifest
- `frozen_action_errors.csv`: method, task/suite, episode, state ID, H32 RMSE, E10 RMSE, E10 max_abs, gripper-specific max_abs, selection_count, mask hash
- `summary.json`: mean/median/P90/worst values grouped by method and task, paired A vs B, A vs A_shared, B vs B_shared, random, full; task-group bootstrap if available, avoid IID confidence claims
- `selection_cost.csv`: selection / gather / attention time separately, measured with GPU sync after warmup (diagnostic only, **not** production speedup claims)
- `FAILURES.md`: explicit list of any sham/null deviation, missing/Q issues, mask mismatch, NaN or saturation

## Stop rule
First evaluate **50% video retention** (keep=49). If A/B show large error, one prespecified fallback is keep=74; if both are low error, try keep=25. Do NOT infer robust pruning from low median RMSE alone; inspect E10 gripper spikes and task-level worst cases. Do not perform closed-loop SR or compile custom sparse kernels yet.

## Final report
Present a fixed-budget paired table: Full vs Random vs A_shared vs A vs B_shared vs B. State clearly which numbers are held-out real FastWAM results, and which are mere CPU/unit-test checks. Do not claim that similarity proves causal redundancy, or that attention key-count reduction equals wall-clock speedup.
