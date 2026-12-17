# Working source — not frozen for submission

Parent: `../one_pass_future_kv_20260924_v1/source_v1`.
Parent content-manifest SHA256:
`ca66b3052f13c28c27f9636d00da2dbaa84dae3ed9500df9cdf32be48b52eed3`.

`source_working` is a separate copy. Its inherited `SOURCE_MANIFEST.json` was
removed because it would describe the unmodified parent, not this implementation.
The authoritative parent manifest remains untouched and can recover that copy.
The copy command could not preserve directory ownership on this filesystem;
CPU tests checked the contents of every one of its 174 manifest-listed files.
Only `src/fastwam/models/wan22/fastwam.py` differs.

Change: an optional boolean mask of shape `[action_horizon]` is appended to the
`infer_action` signature. With a prior present, masked positions use the existing
float32 interpolation. Unmasked positions select the original epsilon exactly.
No mask means the existing all-position interpolation. A mask without a prior,
nonboolean masks and ambiguous shapes are rejected. The new sweep will pass a
first16-true/last16-false mask for N1–9 and use the original fresh branch for N10.

`test_model_prior.py` executes the actual initialization AST block on CPU; it
does not mock that block's arithmetic. It independently compares every N with
the NumPy definition, checks masked-out prior independence, checks exact default
behavior against the parent, and verifies shared seed42 noise. It does not load
weights or test compiled Action-DiT. Those checks remain for the authorized GPU
runtime trace. No schedule has been changed or user-confirmed.

Before submission, freeze a runnable package with a new manifest and explicit
schedule, and record actual network inputs, schedules and observed call counts.
