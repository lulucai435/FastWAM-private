# Confirmed cause: clutter bounds retain process history

The SCO environment-only GPU experiment pt-ldvsbux3 reproduces and isolates the failure at dump_bin_bigbin/demo_randomized episode0, seed4300009. No policy weights, inference, pruning, or formal result writes are involved. Actual worker: NVIDIA H10080GB, PyTorch2.7.1+cu128.

## Evidence

| Case | Only intervention | Outcome |
|---|---|---|
| fresh | Original defaults, saved canonical setup RNG, same seed/config | UnStableError:029_olive-oil,078_phonestand, exactly as both failed B jobs |
| history10 | Same inputs, default x-bounds pre-shifted as by10 prior calls | Setup succeeds; instruction, all actor poses, head/left/right RGB hashes and joint-state hash exactly equal the saved Full canonical scene |

Raw evidence: fresh.json and history10.json. A fresh-repeat case is included in the finite diagnostic job; inspect fresh_repeat.json for its completion.

## Mechanism

Frozen RoboTwin envs/_base_task.py:340 defines get_cluttered_table with mutable list defaults xlim=[-0.59,0.59], ylim=[-0.34,0.34]. Lines343–346 mutate these lists in place with table_xy_bias. dump_bin_bigbin.py:10 sets bias[0.3,0]. After10 prior calls the stored x-range is[2.41,3.59]; the next setup makes it[2.71,3.89], far from the tabletop. GPU output confirms zero clutter objects in this condition, matching the Full canonical record's actor list.

Full invokes setup during expert admission/filtering before policy evaluation. B replay bypasses admission and begins in a fresh process, so identical seed plus Python/NumPy/Torch RNG does not restore the mutated function-default lists. The controlled intervention proves this hidden state is sufficient to explain the exact observed failure and Full/B discrepancy. The value10 is a controlled history intervention, not an independently instrumented count of the original process calls.

## Scope and validity

This is an environment bug exposed by an incomplete replay-state capture. It is not an action-selection failure, CUDA error, resource preemption, or language-candidate regression. We must not skip the stability check or score uninitialized scenes as policy failures.

The saved Full scene is internally reproducible but is not the intended cluttered randomized scene: it contains no clutter. Previous record-integrity checks establish provenance/log consistency and pairing, not correctness of benchmark generation. Retain historical artifacts but flag the affected randomized data and regenerate affected Full and B pairs after fixing generation. Do not silently merge those reruns into the old protocol.

Source search finds nonzero table_xy_bias only in dump_bin_bigbin and put_bottles_dustbin ([0.3,0]); the latter shares the bug path but was not separately GPU reproduced here. Clean conditions do not call clutter generation. Other task processes using zero bias are not implicated by this specific cumulative-shift mechanism. The separate Full click_bell/randomized/id4 duplicated trace remains an independent integrity issue.

## Concrete fix prepared, not applied to active source

proposed_fix.patch copies xlim/ylim/zlim into fresh local lists on each invocation, avoiding mutation of either defaults or caller-owned lists. Validate repeat/history independence on SCO and regenerate canonical Full scenes for affected randomized tasks before replaying B. Simulating corrupted history is diagnostic evidence, not an acceptable production fix. Source in ongoing formal workers remains unchanged.

## Repeat control completed

fresh_repeat.json independently reproduces the same UnStableError for029_olive-oil and078_phonestand after resetting process-default history to zero. Thus the observed sequence is fresh failure → history-only intervention with exact canonical recovery → fresh failure again.
