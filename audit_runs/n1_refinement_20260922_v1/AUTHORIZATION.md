# N1 GPU submission authorization

On 2026-09-22, the user explicitly authorized the prepared N1 GPU task: “N1 GPU 任务授权”.

Authorized scope: one new single-GPU SPOT attempt in `computing-cluster-01e` (`computing_cluster_01e`), workspace `share-space-01e`, profile `loop`, specification `N6lS.Iu.I10.1`, a 14,400-second worker runtime limit, and zero automatic retries.

Run exactly four N1 methods (zero/previous prior at sigma 0.75/0.50), 36 matched episodes each, 144 new episodes total, with H32/E10 and one N10 bootstrap per episode. Do not rerun any existing N10/N2 baseline or baseline offline timing replay.

The authorized command and image are recorded in `PLANNED_SUBMISSION.json`. Execute the immutable `frozen_v1/run.sh`; the 15-file manifest checksum is `30cda6924588a1a7c42d3ced0e9f65256cb490851ddac8fc8d416628e8186d73`.

Fresh pre-submission checks found no matching N1 job, no existing attempt submission record, and no existing output directory. All 15 frozen file checksums passed. The pool reported three idle SPOT GPUs at the time of inspection; capacity is not reserved by this check.

This authorization does not authorize additional replacement attempts, changes to existing jobs, or experiment scope expansion.
