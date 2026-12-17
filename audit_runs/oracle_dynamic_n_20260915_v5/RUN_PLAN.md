# Oracle dynamic-N closed-loop run plan

- Profile/workspace: `loop` / `share-space-01e`
- Pool/spec: `computing-cluster-01e-02` / `N6lS.Iu.I10.1` (1×N6lS 80GB)
- Image: `registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506`
- AFS: `01995896-d54c-7816-90b3-0ce73bce9936`, subdir `/L202500128`, mounted at `/data`
- Frozen source: `/data/code/FastWAM/audit_runs/oracle_dynamic_n_20260915_v5/source`
- Frozen content SHA-256: `a49b4640b62f59e60133e7f62f166e08aa0cc4e4c3fa0a91a93e60d3cf485ee0`
- Base commit: `7faa71108368fbb3b6885649f112af607427a2d4`
- Full output: `/data/ckpt/FastWAM/audits/20260915_oracle_dynamic_n_v5`
- Scheduling: Spot, normal priority, one worker, no retry

## Staged execution

First run a one-task, one-episode preflight from the same frozen source, image,
checkpoint, scheduler and GPU specification. It must verify live GPU identity,
CUDA initialization, environment stepping, all ten proper schedules, raw artifact
write, selected-prefix execution, and independent analysis.

After the preflight passes, run the registered 12 tasks with three matched initial
states each for both fixed N=10 and oracle dynamic N at delta=.01. The full job is
finite and bounded to 12 hours. Alternative delta results are offline summaries
only.

No ACP job may be submitted until the user explicitly authorizes the billable
preflight and full run.
