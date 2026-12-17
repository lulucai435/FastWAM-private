# Deferred LIBERO 20-trial continuation

RoboTwin remains the current GPU priority. Preparing and CPU-checking this launcher does not start LIBERO evaluation or change that priority.

The disabled LIBERO branch in trials20/run_stage.py still describes the historical 50-trial/base-source launch. Do not enable it. This isolated launcher uses the native persistent LIBERO manager from recovery_v1/libero_source, preserving its verified reset-history replay correction, frozen selector and model. Original source/manifests are not edited.

For each method, standard covers all four native suites (40 tasks ×20=800 episodes); libero90 covers the separately reported extension (90×20=1800). All three methods are required, totaling2400+5400. Full is eager/null; B_shared keeps49 or25. H32/N10/E10, seed42, sigma5,30 wait steps and original gripper handling remain fixed. Fixed-prefix episodes0..19 already adopted in trials20 are resumed. All extra historical episodes remain in the original run.

Outputs and canonical pairs remain under trials20/runs/{stage}/libero/{method} and trials20/pairs/{stage}/libero. The RoboTwin scene-fixed report root links these directories. One writer per (stage,method) is mandatory: no duplicate attempts on two pools, no cross-node flock. Different stages/methods have independent outputs. B waits for its stage's Full canonical artifacts before native manager startup. Launch only after querying that previous attempts for the same output are terminal.

CPU checks validate exact method budgets, separate complete scopes and frozen launch sources, and audit historical protected files plus223 adopted LIBERO records. These checks do not establish successful future policy rollout or a final SR. Future GPU launch must verify actual hardware, original real preflight/smoke/resume evidence, recovery evidence, checkpoint/prototype/stats and source hashes. GPU execution remains deferred.

Attempt-level trace provenance is handled by ../resume_artifacts_v1. Original spatial/task4/episode15 has a byte-pinned8+13 trace segmentation; all raw rows are retained and only the final13 match the completed journal. New retries archive uncommitted traces losslessly before native manager startup. The launcher also verifies all completed traces before and after running. Unique attempt names and externally confirmed absence of a previous writer are required.
