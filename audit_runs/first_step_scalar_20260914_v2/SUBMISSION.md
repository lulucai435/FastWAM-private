# ACP submission record

- Submitted: 2026-09-14 14:08:47 Asia/Shanghai
- Job: `pt-srwolhga`
- Display name: `fastwam-first-step-scalar-0914-v2`
- Workspace/profile: `share-space-01e` / `loop`
- Copied from verified job: `pt-cim5pn1e`
- Resource pool: `computing-cluster-01e-02`
- Resource: `N6lS.Iu.I10.1` (`1XN6lS-80GB`, one GPU, 22 vCPU, 230 GiB RAM)
- Quota: Spot, normal priority, zero retries
- Image: `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`
- AFS: `01995896-d54c-7816-90b3-0ce73bce9936`, subdir `/L202500128`, mounted at `/data`
- Frozen source: `audit_runs/first_step_scalar_20260914_v2/source`
- Source content SHA-256: `b2bd650a795788d9a22aca18454ba8a8dcdbb35878a02c91fc2e024b49a9a504`
- Source manifest SHA-256: `d48190c30d813ef28ef0ccdb10f3786d49203c53eb4446ad388ea0650b9df91d`
- Output: `/data/ckpt/FastWAM/audits/20260914_first_step_scalar_v2`
- Runtime hard limit: 3600 seconds

The exact resolved startup command was checked with `sco acp jobs describe` after submission. Image, Spot quota, one-H100 resource, pool, AFS mount, frozen source, and independent output all matched the intended configuration.
