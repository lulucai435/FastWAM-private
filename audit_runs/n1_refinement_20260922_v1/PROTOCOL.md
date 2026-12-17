# Matched closed-loop N1 audit

Objective: `/data/codex-persistent/home/attachments/fc6a7afd-14d7-4af2-b159-2760a805d69b/pasted-text-1.txt`.

Exactly four new policies, each 12 tasks × initial states 0/1/2 = 36 complete
episodes. Total 144 episodes. Reuse the previous frozen 36-episode catalog,
released checkpoint, H32/E10, seed42 CPU-local noise, shift5, observation
preprocessing, gripper behavior, no ensembling and unchanged suite step limits
(400 spatial/object/goal, 700 libero_10). No baseline rerun, including no repeat
of the 558-input N10 offline timing replay.

| Method ID | Post-bootstrap sigma | NFE | Prior | Initial flow |
| --- | ---: | ---: | --- | --- |
| zero_prior_n1_s075 | 0.75 | 1 | zero | 0.75 epsilon |
| previous_prior_n1_s075 | 0.75 | 1 | own previous tail | 0.25 p + 0.75 epsilon |
| zero_prior_n1_s050 | 0.50 | 1 | zero | 0.50 epsilon |
| previous_prior_n1_s050 | 0.50 | 1 | own previous tail | 0.50 p + 0.50 epsilon |

Every episode starts with exactly one N10/sigma1 plan, then switches permanently
to its assigned N1 policy after ten executed actions. Previous priors use only
the episode's own last generated normalized chunk: `A[10:32]` occupies `[0:22]`,
and `[22:32]` is zero. Each N1 grid spans its entire requested interval, with
delta exactly -0.75 or -0.50. Released BF16 timestep casting is preserved:
sigma0.75 timestep is represented as 752, sigma0.50 as 500; this is not an N10 prefix.

No post-bootstrap N10 teacher, R_t, future Video-DiT probe, predicted-future RGB,
adaptive N/sigma, conditional prior gating, training, extra sigma or NFE sweep.

## Reuse and timing

`EXISTING_RESULTS.json` is copied byte-for-byte from the completed, independently
rechecked `pt-g91h9y1l` summary. Existing SRs are N10=35/36, Cold N2=34/36,
Zero N2=35/36, Previous N2=33/36. The existing N10 total is 47.14564970694482 s
of synchronized offline inference on 558 historical inputs. It is reused as
the denominator, not rerun or replaced by a per-call estimate.

The runner requires the same GPU model (H100 80GB HBM3), PyTorch 2.7.1+cu128,
and CUDA 12.8 as that timing run. This does not eliminate cross-job clock/load
variation; report it as a limitation. Do not claim a same-state paired benchmark.

The N1 runtime adapter subclasses the frozen successful N2 timing adapter and
changes only its policy factory. The frozen model/evaluator and timing methods
remain untouched. Action and total prediction use CUDA synchronization. Total
timing includes preprocessing, prior construction, inference, action conversion
and the same Action-range synchronization overhead as before. Model loading,
compile/warm-up, checking/serialization and environment stepping are excluded.
All 36 episode bootstraps count in each method's total time and Action NFE;
steady-state N1 latency excludes them. Every measured call rejects new compiled
graphs. Fifteen frozen-input warm-up calls (3 N10 + 12 N1 = 42 Action NFE) are
recorded separately before any evaluated environment and cannot seed its priors.

## Validation and deliverables

Core validates all four initial-flow equations, noise, full-interval schedules,
own-tail alignment, zero padding, exact cadence and normalized-action shape.
Execution tracing verifies the actual generated prefix. Analyzer requires all
144 complete unique episodes, proper termination and exactly `10 + (plans-1)`
Action NFE per episode. It reuses existing timings by hash, never executes them.

Report SR, per-suite/task counts, Action latency, steady full-plan latency,
planner calls, Action NFE, total inference seconds, speedup and time reduction.
The English Markdown main table includes existing N10/Zero N2 and four new N1
methods. Paired zero/previous tables at each sigma list both directions of
discordant outcomes and their episode identities. Do not treat transitions as
independent samples or interpret a small sample as statistical equivalence.

Shared frozen harness: `a04f83947a895cf79e093a5624816e27d8e3151e141c40bcd26be4bff51ffe20`.
Protected model/evaluator: `c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`.

Submission is pending explicit approval of `PLANNED_SUBMISSION.json`; no new GPU
job has been created for this N1 audit during preparation.

CPU evidence: the combined N1/N2/policy/scheduler regression suite passed 94
tests (`cpu_tests.xml`). N1-only tests additionally exercise the generated
six-row primary report and both paired-comparison sections (`n1_tests.xml`).
These tests include actual small DiT/MoT modules with only VAE encoding replaced
by fixed latents; they are structural/numerical checks, not released-model GPU
or closed-loop success results. The released-model preflight remains inside
the proposed single worker before any evaluated episode starts.
