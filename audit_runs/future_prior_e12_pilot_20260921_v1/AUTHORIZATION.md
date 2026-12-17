# C0 E12 pilot authorization

The user replied "continue" (in Chinese: 继续) to the explicit single-SPOT-GPU
pilot authorization request and repeated it after the assistant confirmed the
exact submission scope. This authorizes this pilot only:

- Profile `loop`, workspace `share-space-01e`, original pool `computing-cluster-01e-02`.
- One worker, spec `N6lS.Iu.I10.1`: one GPU, 22 vCPU, 230 GiB host memory.
- SPOT / NORMAL, at most 3600 seconds execution, zero automatic retries.
- One fixed `libero_10/task0/ep0` episode; observational E12, H32/N10/shift5.
- Released-weight decoder indexing, RGB and frozen-VAE features, all four probe
  seeds, temporal statistics and actual wrong-future controls.
- Unique output `/data/ckpt/FastWAM/audits/20260921_future_prior_e12_pilot_v1`.
- No adaptive prior/sigma/N intervention and no automatic 36-episode submission.

Before submission, a CPU white-image check found float32 resize overshoot to
1.000000238418579. The preparation code now clamps resized RGB to its declared
[0,1] range. The old frozen source is retained unchanged; `source_v2` contains
the fix and its regression test. This is a numerical-boundary fix, not a change
to the experimental protocol or authorized resource scope.
