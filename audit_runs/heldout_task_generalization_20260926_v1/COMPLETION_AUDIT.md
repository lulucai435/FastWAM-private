# Completion audit — held-out task generalization

**Complete.** The full objective in the user-provided attachment has been checked
against the collected artifacts and the final English `RESULTS.md`, not merely
against scheduler success or planned settings.

## Requirement-by-requirement evidence

| Requirement | Authoritative evidence inspected | Result |
|---|---|---|
| Fixed zero-based l19 / V / relative L2, positive-error sign, E16 | Frozen `COHORT.json`, extractor/analysis source, all 856 feature-bundle identities and saved runtime/config | Proven; one fixed candidate, no reselection |
| Four suites, task3–9 only, disjoint from development task0–2 | Frozen task map/cohort/task file, all episode identities, original development input manifest | Proven; exactly 28 held-out tasks |
| Three fixed initial states per task | All 84 archived episode hashes and initial-state vectors compared with the frozen 0/1/2 cohort | Proven; exactly 84 episodes, including all 3 failures |
| Same H32/N10/E16, checkpoint and preprocessing | Frozen original collection source/command, checkpoint/stat hashes recorded after worker verification, saved resolved replay model/data config | Proven; unchanged model/data/inference settings; only offline output-directory metadata corrected |
| Original K4 and full16 definitions | All 772 raw seven-dimensional float32 old/new action pairs independently recomputed; episode boundaries and E16/image continuity checked | Proven; old[16:20] vs new[:4], old[16:32] vs new[:16] |
| No threshold, residual, sign or classifier changes | Frozen source flow and config; strict K4 < 0.1 classification checks for every pair | Proven; no fitted classifier or threshold/sign optimization |
| Identical four-seed aggregation | Every noise identity and seed list; 3,088 future-to-current distances recomputed from saved tensors using two reductions | Proven; seeds71–74, scalar-distance mean, current seed71 |
| Pooled and task-demeaned K4/full16 rho | Full CPU recheck of saved scores; SciPy calculations checked against independent manual-rank implementation | Proven; 0.486619 / 0.434170 and 0.554390 / 0.540881 |
| All per-task rhos | 28 CSV rows, summary rows and rendered Markdown rows checked, with exactly 3 episodes per row | Proven; no task omitted |
| Positive/negative/undefined counts and positive fraction | Signs recomputed from all task rhos | Proven; K4 26/2/0 undefined; full16 24/4/0 undefined; zero counts also reported |
| Per-task median and quartiles | NumPy linear quantiles checked against Python statistics inclusive quartiles | Proven for both labels and cohorts |
| Optional AUROC/AP when classes permit | Independent pairwise-AUC and threshold-group AP formulas; per-task single-class handling | Proven; 676 reliable / 96 stale overall, class prevalence reported |
| Comparison with original 12-task development cohort | Frozen development summary matched exactly; both cohorts' task distributions rechecked | Proven; same score/label aggregation and definitions |
| English report with overall stats, every task, positive fractions, comparison and verdict | Final `RESULTS.md` fully read after publication; 28 task rows counted and all required sections inspected | Proven; descriptive Task-general signal: PASS |
| Actual completion and full coverage | Scheduler SUCCEEDED record, feature and analysis stage return codes, 856 bundles, 3,172 measured calls + 3 warmups, 31,750 Action-DiT NFE | Proven; zero replay environment/training steps and zero job retries |

## Final review scope and limitations

The report explicitly records K4's two negative tasks and full16's four negative
tasks, attenuation versus development, weak positive effects, only three episodes
per task, dependent transitions, and no population confidence interval. PASS
means the selected association survives feature-selection-held-out tasks in these
suites, not universal task-level reliability, causal proof, a deployment safety
guarantee, or proof that tasks were excluded from policy training. The signal
requires the realized current at t+16.

The v1 failure was limited to offline config resolution; all collected episodes
were reused, with no outcome-dependent resampling. No old collection-action or
existing-state KV exact-replay gate was added. All scientific choices remained
fixed before held-out feature results existed.

## Reproducible verification

`review_results.py` completed with exit code0 and printed
`HELDOUT_FULL_POSTRUN_RECHECK_PASS` followed by
`HELDOUT_REVIEWED_REPORT_PUBLISHED`. It read all original inputs and every feature
bundle, not a sample. Frozen source/cohort preflight also passed.

`REVIEW_COMPLETE.json` pins the reviewer script, frozen harness, raw completion
markers and published artifact hashes. It is the authoritative scientific-review
record. `SUMMARY.json` and worker completion markers deliberately retain their
original pre-review `scientific_review_complete=false` flags; they are not edited
after collection. The final review record and report supersede that draft status.

Final deliverables: `RESULTS.md`, `SUMMARY.json`, `per_task.csv`, `fixed_scores.npz`,
`REVIEW_COMPLETE.json`, this audit, and `JOB_COMPLETE_REPLAY_V2.json`. Raw outputs
remain under `/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_replay_v2`.
No required experimental or reporting work remains for this objective.
