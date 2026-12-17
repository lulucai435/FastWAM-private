# Authorization record

The user replied `授权` to the preceding two-item request. This is taken to authorize:

1. The single-state GPU validation in PLANNED_SUBMISSION.json: one SPOT worker,
   1200-second execution limit plus 30-second termination grace, no automatic retry.
2. An independent E=16 Full Fast-WAM observational A/B protocol with new data,
   keeping the original 545 E=10 transitions separate.

Execution order: validate the released-model probe first; only then collect new
E=16 data. No adaptive sigma, dynamic N, classifier, or action modification based
on residual is authorized or planned.

Read-only pre-submission checks found no existing job with this run identity,
verified source/input manifests, and found 21 currently idle SPOT GPUs in the
selected pool. The official SCO workspace component was installed without an
upgrade or profile change. Workspace describe confirms ACTIVE association with
computing-cluster-01e-02, but does not expose numeric member quota fields. The
ordinary ACP admission/quota check remains in force; no quota override or wait
for unavailable quota is requested.
