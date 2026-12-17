# Oracle dynamic-N closed-loop run plan

- Profile/workspace: `loop` / `share-space-01e`
- Pool/spec: `computing-cluster-01e-02` / `N6lS.Iu.I10.1` (1×N6lS 80GB)
- Image: `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`
- AFS: `01995896-d54c-7816-90b3-0ce73bce9936/L202500128`, mounted at `/data`
- Frozen source: `/data/code/FastWAM/audit_runs/oracle_dynamic_n_20260915_v6/source`
- Content SHA-256: `e6db3f4504a3886105db38107f53139be45aa9f04fa835d3138e46bedaff8d15`
- Base commit: `7faa71108368fbb3b6885649f112af607427a2d4`
- Scheduling: Spot, normal priority, one worker, no automatic retry

## Stage 1: exact-path preflight

Run `libero_goal/task0`, one episode, for fixed N=10 and oracle delta=.01 from
the same frozen source and resource specification. Bound runtime to one hour and
write to `/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_preflight_v6`.
The gate requires live H100/CUDA validation, successful simulator stepping, ten
proper sigma=1→0 candidates at every oracle state, selected-prefix equality, and
a passing independent analysis report.

## Stage 2: full registered comparison

Only after the preflight passes, run all 12 registered tasks with three matched
initial states each for both fixed N=10 and oracle dynamic N. Bound runtime to
12 hours and write to
`/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v6`.

No ACP job may be submitted before explicit user authorization.
