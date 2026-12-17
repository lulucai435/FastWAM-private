# Future-KV specificity — preliminary CPU results

**Not a final specificity verdict: 36 initial current caches are still missing.**

Fixed layer19/V/relative-L2; no layer reselection, environment rerun or classifier.
A/C average four scalar noise-seed distances. C metrics are mean ± sample SD over
64 same-task, different-episode assignments, with replacement. SD is not a population CI.

## Full frozen cohort (372 transitions)

| Signal | K4 rho | Task-demeaned rho | Reliable AUROC | Reliable AP |
|---|---:|---:|---:|---:|
| A Future→Real | 0.600929 | 0.537748 | 0.876791 | 0.964568 |
| B Current→Real | Pending 36 caches | Pending | Pending | Pending |
| C Wrong Future→Real | 0.006480 ± 0.046655 | -0.013411 ± 0.037549 | 0.511559 ± 0.031807 | 0.831962 ± 0.014874 |

## Diagnostic only: identical available subset (336 transitions)

This excludes one episode-initial transition per episode and cannot replace the full-cohort result.

| Signal | K4 rho | Task-demeaned rho | Reliable AUROC | Reliable AP |
|---|---:|---:|---:|---:|
| A Future→Real | 0.630724 | 0.531912 | 0.864091 | 0.956104 |
| B Current→Real | -0.213379 | -0.216151 | 0.431452 | 0.747906 |
| C Wrong Future→Real | 0.037379 ± 0.047679 | 0.006563 ± 0.039962 | 0.528178 ± 0.032352 | 0.818548 ± 0.016786 |

Full16, both class AP/AUROC, per-task metrics/signs, all assignment outcomes and A-control
differences are in `PARTIAL_SUMMARY.json`; exact donor identities are in `fixed_scores.npz`.
All reported metrics were recomputed by the separate independent statistics implementation.
Final interpretation awaits complete B and GPU replay equivalence checks.

Independent collection verification also passed: 408 original input hashes,
372 original action residual labels, all 23,808 donor constraints, and raw
distance checks for 48 C samples plus 12 B samples spanning all 12 tasks.
See `CPU_VERIFIED.json` for the exact scope and example identities.

The preliminary evidence supports the importance of the matched future/real
pair: wrong-episode pairing largely removes the association on the full cohort.
The available-subset current-drift control does not reproduce A's strong
positive association. However, the final Specificity verdict is deliberately
withheld until all 36 missing initial current caches complete the B control.
