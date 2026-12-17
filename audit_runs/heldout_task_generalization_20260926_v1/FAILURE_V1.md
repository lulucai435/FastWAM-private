# v1 failure and offline-only recovery

Job **pt-ygmo479i** is FAILED. Scheduler start: September26, 2026 at15:51:10
+08:00; completion:16:49:05 +08:00. Hardware was NVIDIA H100 80GB HBM3,
torch2.7.1+cu128 / CUDA12.8. No platform or application retry occurred.

## Preserved work

- Collection completed in3134.37 seconds: all28 held-out tasks, all84 fixed
  episodes, exactly21 episodes per suite. All81 successes and3 failures retained.
- The completed catalog contains856 planning states and772 adjacent E16 pairs.
- CPU recovery validation independently checked every episode/plan hash,
  initial-state identity, episode boundaries, E16 pairing, image continuity,
  original float32 K4/full16 labels and strict K4 < 0.1 classifications.
- Collection files and original frozen_v1 source are unchanged. No rollout needs
  to be rerun. Episode success is not a result for the signal-generalization test.

## Root cause

The offline harness loaded `collection/manager_config.yaml` using OmegaConf
outside a Hydra initialization context. Its top-level training `output_dir`
contains `${now:%Y-%m-%d}_${now:%H-%M-%S}`. At extract_features.py line36,
`OmegaConf.save(..., resolve=True)` attempted to resolve that unused training-log
path without Hydra's `now` resolver and raised `UnsupportedInterpolationType`.

The failure occurred before model instantiation, warmup or feature extraction.
The features directory is empty; there are no state tensors or inference counts.
This is a harness configuration bug, not Spot reclamation, CUDA failure or an
action/KV numerical-equivalence assertion. CPU testing of Hydra's original
collection command did not cover standalone replay loading; a regression test
now reproduces the actual failure from the saved config in that context.

## Correction and remaining work

Pin the non-inference top-level output directory to the replay destination before
resolving the saved config. Regression tests verify that resolved model/data
subtrees and all evaluation parameters except output_dir are unchanged. Keep
the existing FUTURE_PRIOR=false offline override. All scientific settings stay
fixed, including l19/V/relative-L2, positive-error sign, seeds71–74 and mean of
scalar distances; no signal values were available to inform the correction.

A separate frozen_v2 replay entrypoint will reuse the exact original observations
and actions. It creates a fresh output directory, runs no LIBERO environments,
and performs only fixed features plus analysis. Expected3172 measured calls,
three warmups,31750 Action-DiT evaluations. This is not an experimental redesign.

The recovery staging preflight and all11 CPU tests passed, including the new
standalone-config regression. GPU replay is still required. The original
one-attempt resource authorization is exhausted; the proposed v2 job requires
fresh authorization. No replacement job has been submitted.

Evidence: original `runtime.json`, `catalog.log`, `features.log` and `INPUTS.json`
under `/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_v1`;
`REPLAY_PROTOCOL.md`, `frozen_v2/REPLAY_PROVENANCE.json` and the recovery CPU
validation record beside this file.
