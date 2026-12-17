# Authorized prior-guided compute sweep, attempt v1

User authorization: “OK,我知道了,可以提交，授权”, in response to the recommended
shift5 / actual start_sigma=N/10 independent sampler. No resource expansion.

- Profile `loop`; workspace `share-space-01e`.
- Display name `fastwam-prior-compute-0927-v1`.
- Pool `computing-cluster-01e`, one `N6lS.Iu.I10.1` worker / one GPU.
- SPOT / NORMAL; zero retries; fault tolerance/anomaly retry disabled.
- Image `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`.
- AFS `01995896-d54c-7816-90b3-0ce73bce9936`: `/L202500128`→`/data`, `/share-folder`→`/share`.
- Six-hour worker timeout; output `/data/ckpt/FastWAM/audits/20260927_prior_guided_compute_v1`.
- 772 states, 42,460 measured NFE, 30 warmup NFE; no environment/training steps.

Command:

```bash
bash /data/code/FastWAM/audit_runs/prior_guided_compute_20260927_v1/frozen_v1/run_compute.sh /data/code/FastWAM/audit_runs/prior_guided_compute_20260927_v1/frozen_v1/RUN_PLAN.json /data/ckpt/FastWAM/audits/20260927_prior_guided_compute_v1
```

Frozen plan SHA256:
`3776cde6330c145cafbdc17cd91f819d82fc5bffcade6006df551253802b094d`.
Source manifest SHA256:
`d57bcf718bc1df5aadf1faa1be254d1a930469ecd448a735032e7fb5ae17ca59`.
174 pinned source files; only the model prior-mask implementation differs from
the previous source snapshot. 15 pinned harness/catalog/test files.

Preflight: 34 tests passed on the frozen copy; shell syntax passed; no existing
job matched this display-name prefix. The prior successful job's live description
confirmed the same pool, one-GPU specification, image and both AFS mounts.
The installed CLI has no workspace/quota component; no component was installed
or account configuration changed. This is a single-GPU request, with admission
and actual hardware to be checked on the new job.

Job ID: `pt-6s9idvd9`; initial verified state: `STARTING`.
`JOB_SUBMITTED.json` records the resolved command, owner, pool, image, one-GPU
request, both PV_AFS mounts and zero-retry settings, all checked against this plan.
Submission is not scientific completion; the result verdict remains pending.
