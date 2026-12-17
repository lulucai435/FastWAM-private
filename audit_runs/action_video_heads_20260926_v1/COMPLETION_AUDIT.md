# Requirement-by-requirement completion review

The requested scientific audit is complete with a PARTIAL finding. This does
not mean every head is specialized or that all measured effects transfer to
compiled production inference.

| Requirement | Current evidence and outcome |
|---|---|
| Original/current KV only; no future action attention | Frozen source and scoped hook inspected; single-frame and 98+32 key assertions ran for every diagnostic layer. Source manifest and harness hashes independently verified. Runtime records current-only path. No source edits. |
| Prefer frozen states; no initial environment reruns | All 108 input hashes verified against the frozen cohort; 12 tasks, 36 episodes, first/middle/last selection including failures. Runtime records zero environment/training steps. |
| Actual model dimensions, not assumed counts | Successful runtime: 30 layers, 24 heads, dimension128; Action hidden1024; Q/K projection3072; video grid7x14. All archive dimensions verified against this runtime. |
| Video/action-token attention | Every archived query's two masses sum to1; per-head descriptors and report examples available. |
| Camera/spatial attention | Two camera masses sum to video mass; each camera's quadrants sum to its mass. Centers, dispersion, entropy, peaks and maps retained. Camera order verified against source image concatenation. Camera fractions checked where video mass is nonnegligible. |
| Action positions1..32 and denoising steps1..10 | All108 arrays have shape10x30x24x32x23 and recorded schedules match saved schedules. Position/step summaries and exported figures produced. |
| Task/episode/state coverage | Exact selected108 keys,12 tasks,36 episodes checked; repeated measurements kept separate from task-level contrasts. |
| Descriptor per layer/head | 720 descriptor rows in heads.csv; full mean/std/position/step/spatial data in HEAD_DESCRIPTORS.npz; FP64 independent arrays and representative summaries retained. |
| Intra-head/inter-head variation | Independent FP64 variance recomputation agrees within measured FP32 rounding; within-layer and global variation recorded. Nested task/episode/state/step decomposition sums to full within-head variance. |
| Head-ranking stability | Independent leave-one-condition-out ranks recomputed for all task/episode/state/step groupings. Constant ranks remain undefined. No IID p-values. |
| Only intervene if stable groups appear | All three prespecified discovery winners independently recovered; exact pairs pass validation episode gates. Six heads selected before their intervention outcomes. |
| Block video / camera while retaining action KV | Frozen intervention code inspected, including retained-key indices and original mask. Synthetic unit tests proved head isolation/action-key retention; production runner performed all planned conditions. |
| RMSE, maximum action difference, optional first-k | All576 stored actions re-evaluated against eager and compiled baselines; H32 RMSE, max difference and first4 RMSE match recorded values. Exact expected24x6x4 identity set, no duplicates or omissions. |
| Numerics not silently changed | Observer-vs-eager exactly0 for108 states; compiled-vs-saved exactly0;144 sham actions exactly match eager. Eager/compiled drift quantified prominently. Repeated compiled zero drift is a runner record, not a separately archived array. |
| Functional evidence beyond visualization | Per-head intervention sizes and matched camera/high-low task contrasts reviewed; numerical limits and outliers explicitly reported. No semantic labels assigned. |
| Requested short report items1..7 | REPORT.md describes implementation, dimensions, patterns, stability, specialization assessment, interventions and explicit PARTIAL verdict. |
| No unsupported pruning proposal | No pruning proposal or closed-loop benefit claim. |
| Task actually finished | Cluster describes pt-u1xqij30 as SUCCEEDED. RAW_COMPLETE records108 states and576 interventions. Full coverage independently verified; no further GPU job required for this exploratory report. |

Evidence limits are part of the conclusion: raw Q/K tensors were not archived;
softmax implementation is supported by frozen source/tests and distribution
checks, not a second Q/K reconstruction. Eager-vs-compiled differences remain;
this audit cannot establish identical specialization under compiled numerics.
Only three states per episode and one saved noise were profiled. The task split
is held-out episodes, not unseen tasks. These limit generalization rather than
leave the requested exploratory analysis unfinished.

New analysis artifacts were produced by verify_results.py,
summarize_review.py and finalize_report.py. Raw GPU outputs and the frozen
harness were preserved. Figures were visually inspected. Final artifact hashes
are recorded in COMPLETION.json.
