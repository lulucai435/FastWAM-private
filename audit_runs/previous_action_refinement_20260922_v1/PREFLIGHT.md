# Pre-submission checks

- 47 policy/runtime/analyzer/scheduler CPU tests passed. See `cpu_tests.xml`.
- All 558 staged historical inputs passed bitwise float32 proprioception
  reconstruction using the actual frozen `quat2axisangle` and
  `_extract_sim_state` functions (AST extraction, no simulator instantiation).
- All 558 historical noise, initial-flow and BF16 N10 schedule records passed
  the policy numerical contract. No model was run for these CPU checks.
- Protected model/evaluator snapshot: all 213 files verified; content SHA256
  `c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb`.
- Installed ACP create help inspected. Automatic retries are zero and both
  fault tolerance and anomaly detection are disabled. The startup command is
  bounded by a 14,400-second timeout and 30-second termination grace.
- Fresh original-pool usage query reported 4 idle SPOT GPUs (not a reservation).
  The worker-spec query confirmed `N6lS.Iu.I10.1`: 1 GPU, 22 CPUs, 230 GiB,
  zone `cn-sh-01e`. Actual hardware remains a worker-runtime check.
- A read-only scan of the newest 100 workspace jobs found no matching display
  name or startup command. Recheck immediately before submitting.
- The local environment has no usable GPU. The released-model forward and
  compile gate runs inside the single authorized worker, before any evaluated
  episode. A failure does not authorize an automatic replacement attempt.
