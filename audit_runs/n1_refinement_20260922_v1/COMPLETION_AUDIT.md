# N1 completion audit

Status: PASS. The full original objective is achieved; no GPU work remains.
The preceding result-collection turn was progress: it established terminal
success and independently recomputed all 144 episodes. No new GPU job, extra
policy, baseline rerun, or narrower substitute was used to close this goal.

## Authoritative evidence

- Original objective: `/data/codex-persistent/home/attachments/fc6a7afd-14d7-4af2-b159-2760a805d69b/pasted-text-1.txt`.
- Job: `pt-632p5jom`, SUCCEEDED, completed 2026-09-22 21:03:13 Asia/Shanghai,
  zero retries. Full response archived in `FINAL_JOB_STATUS.json`.
- Raw outputs: `/data/ckpt/FastWAM/audits/20260922_n1_refinement_v1`.
- Runtime: NVIDIA H100 80GB HBM3, PyTorch 2.7.1+cu128, CUDA 12.8.
- Revalidated all 15 N1 harness, 570 shared harness and 213 protected-source
  entries. All copied historical-input/result provenance matches original files.
- Independently replayed the CPU verifier over every saved plan, not GPU/model
  inference. Recomputed SUMMARY.json and worker RESULTS.md match exactly.
- Runtime configuration equals the previous matched audit configuration except
  the two output-directory strings. Disabled optional paths were inspected.
- The preserved 94 combined regression cases and 47 overlapping N1-specific
  cases have no failures, errors or skips; real raw traces provide final evidence.

## Requirement-by-requirement acceptance

| Original requirement | Inspected evidence and acceptance |
| --- | --- |
| Reuse all four old N10/N2 baselines; do not rerun | Frozen EXISTING_RESULTS and INPUT_PROVENANCE match original artifacts. Runner dispatches only four N1 methods; no replay_baseline call. Runtime rerun/replay counters zero; no BASELINE_REPLAY output or log marker. Old SRs remain 35/36, 34/36, 35/36, 33/36. |
| Exactly four methods; 12 tasks × three initial states each | Completion marker and all hashed payloads contain exactly 144 distinct method/suite/task/initial-state identities, 36 per method. Frozen baseline catalog matches every saved initial state. |
| H32, E10, released settings unchanged | Frozen source and assets are checked by the executed startup path. Runtime config matches the prior audit except output paths. Every normalized chunk is 32×7; actual executed actions match generated prefixes, with replanning after ten actions. The last prefix may end early on task success. |
| A: zero N1, sigma 0.75, x=0.75epsilon | N1Policy.accept and independent raw verifier reconstruct seeded noise and exact float32 initialization on every plan. Actual one-step delta is -0.75. |
| B: previous N1, sigma 0.75, x=0.25p+0.75epsilon | Same exhaustive checks with previous prior reconstructed from the policy's own immediately preceding saved generated chunk. |
| C: zero N1, sigma 0.50, x=0.5epsilon | Same exhaustive initialization checks; actual one-step delta is -0.50. |
| D: previous N1, sigma 0.50, x=0.5p+0.5epsilon | Same exhaustive initialization and own-prior checks at fixed sigma 0.50. |
| Proper one-step sampler to zero, not an N10 prefix | Inspected FastWAM.infer_action and scheduler.build_inference_schedule; every N1 trace has one counted Action forward and negative delta equal to minus its start sigma, endpoint zero. BF16 timestep quantization is disclosed in RESULTS.md. |
| Tail A[10:32] maps to p[0:22]; final ten positions zero | Independent policy reconstruction checks exact previous action equality and all padding rows for every previous-prior plan. |
| One N10 bootstrap then permanent N1 | Every episode begins with NFE10/sigma1; all subsequent plans are fixed NFE1. 144 bootstrap calls; all historical bootstrap RMSEs zero. Total per episode is 10+(plans-1). |
| Self-contained previous prior; no teacher after bootstrap | New policy instance at each episode; only own accepted output enters the next prior. Runtime wrapper verifies exactly one inference call and assigned Action NFE per plan. |
| No R_t, future probe/RGB, adaptation, training, gating, extra sweep | Fixed four-method source dispatch inspected; model infer_action is no_grad/eval; all optional evaluator paths disabled. No future probe/cache or teacher calls, no optimizer/training path. Normal current-observation visual conditioning is retained. |
| Actual synchronized Action and complete-plan latency | Shared RuntimeAdapter timing source inspected: CUDA synchronization bounds both measurements. Finite positive real timings checked for every plan; no new measured compiled graph. Action time includes its internal loop overhead; plan time includes preprocessing/prior/action conversion. |
| Include bootstrap in total calls/NFE/time, exclude from steady latency | Independent aggregation partitions every plan by bootstrap flag, requires 36 per method, and sums all plans for totals. 2,304 calls and 3,600 Action NFE overall; warm-up 15/42 kept separate. |
| Exclude environment, load, warm-up, compile, validation, serialization | Timers surround only predict/inference; policy.accept checks and saving occur after the timer, env.step outside predict. Warm-up precedes episodes, compilation guard applies on every measured call. |
| Report measured speedup and percent reduction | Each total uses existing measured N10 47.14564970694482 s divided by new measured totals; no NFE proxy. GPU/software match old runtime. Cross-job/trajectory-length limitations disclosed. |
| Six-row primary table and complete accounting | Local English RESULTS.md contains N10, Zero N2 and four N1 rows, plus Action latency, calls, NFE, bootstrap seconds and timing distributions. Full old results retained in RESULT_RECHECK.json. |
| Prior comparison at both sigmas | Paired episode identities recomputed: 0.75 = 34 both succeed, one previous-only, zero zero-only, one both fail; 0.50 = 34 both succeed, one previous-only, one zero-only, none both fail. |
| Answer both scientific questions without expanding scope | RESULTS.md interpretation supports N1 on this matched set after N10 bootstrap, without claiming equivalence; reduced sigma gives no larger net prior benefit. No additional runs or methods added. |

## Reproduction

Run from the repository root (CPU only; read-only on experiment artifacts):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python audit_runs/n1_refinement_20260922_v1/verify_completion.py
```

The command returns the recomputed result, original report and checks as JSON.
COMPLETION_AUDIT.json additionally records the final platform state and reviewed
configuration equivalence. Original worker outputs and all frozen snapshots were
preserved unchanged. READINESS_AUDIT.md describes historical pre-submission state,
not the final state.
