# Compiled current-KV mismatch: root-cause diagnosis

Status: offline localization completed for all four states; new GPU diagnostic
**authorized, preparing submission**. Detailed evidence: `OFFLINE_FINDINGS.json`.
The original audit is preserved, including its failed compiled acceptance result.
No production model, scheduler, weights, or thresholds are changed by this diagnosis.

## What existing evidence can establish

The baseline and joint compiled paths have exactly identical current K/V at
layer 0, with the first saved-cache difference appearing at layer 1. K/V is
captured before each layer's attention, so this brackets the source between
layer-0 K/V construction and layer-1 K/V construction. It does NOT isolate
self-attention alone: Q, output projection, residual, cross-attention, MLP,
and next-layer normalization/projection were not saved.

Comparing compiled with eager is a distinct question: current-only compiled
inference already differs from current-only eager inference at layer 0.
The baseline/joint comparison must remain within the same mode.

Changing future seed gives identical recorded scalar error metrics, but full
seed-72 tensors were not saved. Direct tensor equality under fixed shape is
therefore still unproven by the old GPU artifacts.

The old launcher's compiler cache was worker-local
`/tmp/fastwam-future-kv-inductor`; generated kernels were not archived in the
audit output. The present CPU environment has no CUDA device. An offline
analysis cannot establish which GPU kernel or compiler rewrite is responsible.

The installed TorchInductor `config.py` documents `emulate_precision_casts`
(default false): fused low-precision operators may omit intermediate
downcast/upcast pairs present in eager execution. This is a concrete candidate
for the compiled/eager gap, not proof of the compiled 98/294-token gap.
A targeted diagnostic may compare a fresh compilation with
`TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1` against the original, preserving
the original results and recording whether shape-dependent fusion changes.
Do not confuse TF32 precision options with a proven explanation of this BF16 run.

## Minimal GPU diagnostic protocol

Use one previously audited Long state, the same released weights, BF16,
action seed 42 and frozen production code. Do not run any environment steps.

1. Reproduce the original, uninstrumented current-only/joint compiled gap;
   compare with the saved actions and all current K/V. Repeat identical inputs
   and reverse invocation order to check replay determinism and buffer lifetime.
2. Hold joint shape at 294 tokens, change future noise (seeds 71/72 and zeros),
   and compare actual current K/V and action tensors element by element.
   Save all variants, not only scalar error metrics.
3. Instrument the first two video blocks: modulation/normalization, Q/K/V,
   RoPE, self-attention output, projection/residual, cross-attention, MLP,
   and next-block K/V. Record the earliest mismatch and its input equality.
4. Instrumentation can change graph fusion. Verify instrumented final current
   K/V against the uninstrumented graph before attributing a cause; if it changes
   the symptom, use compiler debug outputs/operator-level replay instead.
5. Replay candidate operators with matched current inputs at 98 vs 294 tokens;
   record actual SDPA backends/kernel names and generated compiler code. Apply
   targeted diagnostic interventions (fixed attention backend, operation
   boundary/precision) one at a time; check whether the isolated discrepancy
   and original full-path discrepancy respond as predicted. Do not call an
   inference a root cause merely because one broad fallback removes the gap.

Archive compiler logs/kernels and intermediate tensors to AFS. Report proven
findings separately from unresolved alternatives. Do not ship a fix, relax
acceptance thresholds, or replace the single joint pass with two production
forwards as part of this diagnosis.

## Resource request requiring authorization

One job, one worker, one SPOT GPU on `computing-cluster-01e`, specification
`N6lS.Iu.I10.1` (22 CPU / 230 GiB RAM), NORMAL priority, zero automatic retries,
at most 3600 seconds of worker execution plus 30-second termination grace.
Workspace/profile: `share-space-01e` / `loop`. Use the previously verified image
`registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`.
AFS `01995896-d54c-7816-90b3-0ce73bce9936`: `/L202500128` -> `/data` and
`/share-folder` -> `/share`. Verify live hardware; previous worker was H100 80GB.
Proposed unique output: `/data/ckpt/FastWAM/audits/20260924_one_pass_future_kv_diagnosis_v1`.

The cluster-operations skill requires explicit authorization for this new
billable job. The user separately authorized this diagnostic; see AUTHORIZATION.md.
The prior authorization was consumed by `pt-gqpwf843` and is not being reused.
