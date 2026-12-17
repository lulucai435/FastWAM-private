# Feasibility audit completion evidence

Objective: the supplied “Fast-WAM Adaptive Action Refinement — Feasibility Audit
Plan”, sections 0–10. This is a bounded inference audit of an existing checkpoint.

Run root: `/data/ckpt/FastWAM/audits/20260912_034314/audit`.
Analysis root: [analysis](/data/ckpt/FastWAM/audits/20260912_034314/audit/analysis).
Preflight root: `/data/ckpt/FastWAM/audits/20260912_033118/preflight`.

| Requirement | Authoritative evidence and verification | Result |
| --- | --- | --- |
| 0, 8, 9: inference only; no training, predictor, Video-DiT feature extraction or final adaptive method | Reviewed complete worktree diff and new audit files. Run command invokes LIBERO inference and CPU analysis. Original model weights are loaded, not optimized. | Satisfied |
| 1: official source and released inference configuration | Git remote is `https://github.com/yuantianyuan01/FastWAM.git`; HEAD `7faa71108368fbb3b6885649f112af607427a2d4`. README’s released checkpoint path specifies sigma shift 5.0; `manager_config.yaml` matches. LIBERO HEAD is `8f1084e3132a39270c3a13ebe37270a43ece2a01`. | Satisfied |
| 1: checkpoint, matching statistics and Wan components | Worker log records successful component and checkpoint loading and matching statistics path; preflight succeeded. Checkpoint/statistics fingerprints are recorded in `ADAPTIVE_REFINEMENT_AUDIT.md`; verifier rechecks statistics hash. No training demonstrations are required or installed. | Satisfied |
| 1: LIBERO assets and official initial states | 12 complete successful rollouts and videos; verifier matches all 12 recorded initial states to the official files and checks task BDDL paths. OSMesa render fallback is documented. | Satisfied |
| 1: standard released baseline reproduction | Preflight result is 1/1 success with `AUDIT.enabled=false`; formal run result files are 3/3 for each of Spatial, Object, Goal and LIBERO-10 task 0. Worker status is `done`, message `completed=4 skipped=0`; pending/failed queues are empty. | Satisfied for the requested small audit, not a full benchmark reproduction |
| 1: H, E, D, Nmax, normalization, noise, flow and execution paths | Source/config inspection and record verification give H=32, E=10, D=7, Nmax=10. `FastWAM.infer_action`, `WanContinuousFlowMatchScheduler`, `_denormalize_action`, and `action_chunk[:replan_steps]` are documented. Seed=42 CPU noise and bf16 schedule match every recorded baseline. | Satisfied |
| 2: all control states, actions, executed counts, observations, IDs and termination | 188 replans, 188 valid dual-camera observation archives, 12 episode JSONs; verifier checks continuous indices, environment steps, finite HxD arrays, executed baseline prefixes and final termination. | Satisfied |
| 2: unchanged baseline action behavior | Default sampler schedule is bitwise equal to the released formula at all 10 audited NFEs in float32 and bf16; source diff preserves the default Gaussian/denoising path. Only baseline actions enter `env.step`; all saved execution arrays match the denormalized baseline prefix. Audit-disabled evaluator no longer adds unsupported metadata kwargs to other model variants. | Satisfied; this is not a claim of bitwise reproducibility of separate render/GPU runs |
| 3.1–3.5: aligned tails, per-offset and chunk error, multiple prefixes, separate arm/gripper metrics | 176 valid within-episode transitions, 22 offsets, prefixes 1/2/4/8/16. `A_transitions.csv`, `A_offset_summary.csv`, `A_prefix_summary.csv`; independent float64 recomputation checks the normalized errors. | Satisfied |
| 3.6: optional stochasticity check | Fixed per-call seed supplies identical noise in the evaluated path. No independent varied-seed repeat was necessary; cached controls are explicitly identified. | Optional check not run |
| A1–A4 | A1 all-action/arm/gripper offset plot; A2 task-balanced successful trajectory plot; A3 all-transition histogram; `ABC_task_summary.csv` and report task table. All figures inspected. | Satisfied |
| 4.2–4.7: baseline reference, simple prior, correct intermediate flow, small grid, same-NFE cold controls | 83 prior-bearing states; old 22-step tail left-aligned with a 10-step zero suffix. Grid sigma=0/.25/.5/.75/1 and requested NFE=2/4/6/10. Partial-flow schedule starts at inverse-shifted u and ends at zero. Tests validate integration endpoint and exact shared noise dispatch. | Satisfied |
| 4.8 and B1–B4 | All 20 grid cells contain overlap and full-horizon errors; paired convergence and heatmaps use the same 83 states. Benefit trajectories show positive and negative cases. Required-refinement table and plot retain coverage: cold 83/83, warm 79/83 at delta .01. | Satisfied |
| 5.2–5.7: independent cold-NFE oracle | 95 states, cold NFE 1–10; every schedule spans sigma 1→0 and uses saved baseline noise. All raw errors and per-state minima independently recomputed. | Satisfied |
| C1–C4 | Representative easy/hard convergence curves, N* histogram and task-balanced trajectories; task-wise table. Sensitivity at delta .005/.01/.02/.05 is retained with complete histograms. | Satisfied |
| 6, 7, 10: interpret A→B and independent C; report four decisions before a final method | Final report includes baseline facts, all grids/plots, positive and negative examples, task variation, threshold sensitivity and four decisions. It identifies post-hoc grid selection, early-state sampling, reference-distance limits and absent closed-loop alternative execution. | Satisfied |

Final verification commands are the audit pytest file (14 tests), compile checks,
shell syntax checks, `git diff --check`, and the full raw-data verifier. The verifier
does not use the analyzer’s metric functions. Its output is preserved as
[verification.json](/data/ckpt/FastWAM/audits/20260912_034314/audit/analysis/verification.json).

The next stage described in section 9 is expressly outside this implementation
task. Positive feasibility results do not add a requirement to train a predictor
or run a large benchmark before closing this goal.
