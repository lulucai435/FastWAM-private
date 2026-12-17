# Local integration error numerical audit (Phase 1 only)

Task specification: attachment `bf2e0c55-a0ef-4d7d-adce-936a8fb83432/pasted-text-1.txt`.

## Frozen design

- 72 existing states: first and middle-index saved replan from each of 36 episodes, covering 12 tasks / four suites. Selection never uses d29 or N*.
- Original observations, normalized/raw proprio, language, noise/seed, checkpoint and sigma shift are retained with hashes. One conditioning cache per state is reused across all integrations.
- Fixed tolerance on normalized action-flow state: atol=.001, rtol=.01; identical componentwise scale for estimated/true errors. No tuning by task or observed outcomes.
- Anchor trajectory: released proper10 sigma schedule, built in float32 with shift5; k=1..9. Reference integrations use uniform actual-sigma grids; they are independent offline numerical integrations, not a scheduler/controller change.
- Model weights and forward precision remain bfloat16. Numerical state accumulation is float32 to avoid BF16 per-update rounding masking Euler convergence; explicitly record this audit precision choice, not bitwise equivalence to released BF16 integration.
- Dense full-state trajectories N=50/100/200 check endpoint convergence and are saved with sigma/x/v. Every local branch starts from exactly the anchor x_k, not a different global reference trajectory.
- Candidates: rho=.5/1/2/4/8 and direct-to-zero. Requested and effective ratios/clipping are recorded separately; clipped duplicate endpoints are not silently treated as independent evidence.
- Local references independently integrate each candidate interval with 50/100/200 subdivisions, reusing cached v_k as the first slope. Same-state branches may be batched only after batch-vs-single numerical parity is verified on GPU.
- Reference qualification: delta(100,200) ≤10% of the measured one-step candidate error in the same WRMS scale. Unresolved cases are reported separately; they cannot support estimator calibration or a safe predictive-horizon claim. Near-boundary numerical uncertainty must be exposed, not rounded into safe accepts.
- Primary tau_hat is the requested +h²c/2. For Euler-minus-reference, its leading vector sign is opposite; WRMS comparison is unaffected and the analytic test checks this.
- Estimator performs arithmetic only, zero Action-DiT calls. Dense ground-truth calls are separately counted; no Jacobians, training, N* prediction or policy rollout.

## Resource request (not submitted)

Profile `loop`; workspace `share-space-01e`; pool `computing-cluster-01e-02`;
spec `N6lS.Iu.I10.1`; one worker / one GPU; Spot; automatic retries zero;
maximum wall-clock two hours. Use the prior versioned image
`registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`
and AFS `01995896-d54c-7816-90b3-0ce73bce9936`, subdirectory `/L202500128`, mount `/data`.
Actual GPU must be verified at startup; a spec name is not hardware proof.

Run a four-suite preflight first to check reference convergence, conditioning/noise identity,
batch parity, precision and throughput. Continue to 72 states only after those checks;
otherwise stop with preserved diagnostics, no automatic resubmission. Source must be frozen
and checksummed before submission. The loop-cluster-operations skill requires explicit
authorization for this new billable job; authorization is currently pending.

Proposed output: `/data/ckpt/FastWAM/audits/20260916_local_integration_error_v1`.

## Required completion (not yet achieved)

Preparation status: 72-state manifest completed and checked (two states per
episode, no N* or feature fields). Fixed checkpoint SHA256:
`1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579`.
Nine CPU tests pass for fixed reference collection, numerical primitives and summary denominators,
conditional underestimation tails, sigma boundaries and unresolved references.
No GPU submission or measured Fast-WAM local-error samples yet exist.

`collect_local_integration_error.py` now constructs all fixed dense/full/local
branches and saves anchor/reference sigma/x/v arrays without overwriting attempts.
It verifies zero additional field calls during estimator computation. A complete
state uses 704 vector-field invocations (including batched local branches),
19,095 logical action evaluations; the estimator itself uses zero. Actual GPU
throughput and batch parity must be measured before committing to all 72 states.

Save raw dense/local traces and all state×anchor×candidate rows. Independently recompute
safe-step FAR, accepted counts, rejection rates, Pearson/Spearman, underestimation tails
(conditional on true>estimate) by rho, sigma bin, task and suite. Add arm/gripper diagnostics
with common tolerances. Save convergence tables and five requested diagnostic plots.
Inspect plots and produce README answering calibration, predictive horizon, failure regions
and Go/No-Go. Neither CPU analytic tests nor a launched worker count as completed audit.

## Local preparation commands

```bash
pytest -q tests/test_local_integration_error_core.py
/data/code/FastWAM/.venv/bin/python experiments/libero/prepare_local_integration_error_audit.py --inventory /data/ckpt/FastWAM/audits/20260915_token_dispersion_calibration_v1/raw/primary_inventory.json --output audit_runs/local_integration_error_20260916_v1/sample_manifest.json
```
