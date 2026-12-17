# E16 单 episode pilot：已完成并复核

**最终状态：SUCCEEDED，2026-09-19 18:37:25 +08:00 结束，运行 8 分 53 秒。**
1 个成功 episode、26 次 planning、25 个连续 transition、100 行四-seed residual。
全部阶段与结果复核通过，但科学证据仍不足：主指标 rho=0.257、AUROC=0.619，
对应 drift AUROC=0.714；不能据单 episode 宣称预测可靠性成立。
完整解释与产物链接见 [RESULTS.md](RESULTS.md)，复核见 [RESULT_RECHECK.json](RESULT_RECHECK.json)。

以下保留提交和启动历史。

用户回复“授权提交原池单卡 SPOT pilot”后，于 2026-09-19 **18:28:25 +08:00**
创建任务 **`pt-rt34m55o`**（`fastwam-future-prior-e16-pilot-0919-v1`）。首次 describe
确认 18:28:32 开始、平台 RUNNING / worker Running，命令、镜像、单卡资源、
用户 PV_AFS 挂载与零重试均符合冻结计划。
18:31:25 +08:00 从 worker 的 `runtime.json` 确认实际 **H100 80GB HBM3**、
PyTorch 2.7.1+cu128 / CUDA 12.8；模型资产校验通过，已进入
`normal_full_policy_collection` 阶段并写出 manager config。尚未验证实际 rollout
步数推进，也没有统计结果。见 [STARTUP_VERIFICATION.json](STARTUP_VERIFICATION.json)。
详见 [submission.json](submission.json) 与 [AUTHORIZATION.md](AUTHORIZATION.md)。
`PLANNED_SUBMISSION.json`、`PREPARATION_RESULT.json` 与首次 `submission.json`
保留各自历史状态，后续证据另存，不回写历史。

这是新 Experiment B 的真实采集/分析链路预检，不是旧 dynamic-N 实验，也不是 12-task 全量统计。v2 单状态实现核验已通过，见 [v2 RESULTS.md](../future_prior_probe_20260919_v2/RESULTS.md)。

## 明确范围

- `libero_10/task0`（将 alphabet soup 与 tomato sauce 放入篮子），固定初始状态 0，仅一个完整 episode，不按成功情况补采。
- 保持正常 Full action generation：H32、N10、shift5、BF16 compiled、seed42。按已选择的独立 E16 协议每次执行 16 步；不与旧 E10 的 545 个 transition 混合。
- 每次正常规划后复用现成 KV，固定 seeds 0/1/2/3，各加一次 Video forward、不加 Action forward，不让 R 影响动作。
- 无损双摄像头 clip 偏移 [0,4,8,12,16]，训练预处理 + released causal VAE 槽 1，与下一次实际重规划对齐。
- 完成 M4 per-transition 表、K4/full16 标签、三种 R、seed 排名、Spearman、MI/shuffle、-R AUROC/AP、drift 与错配 future controls、三幅散点图。只有一项任务，因此这些 pilot 统计仅供链路检查，不能证明跨任务或状态级可靠性；单类 AUROC 等不可识别指标必须报告不可用。
- episode 终止时不补规划构造假 transition；至少两个真实 transition 才算技术预检完成。不满足则报告失败/不足，不自动换初始状态。

## 冻结与资源计划

204 文件，base commit `7faa71108368fbb3b6885649f112af607427a2d4`；源码内容 SHA `b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7`。模型、预处理和探针的 69 个受保护文件均与通过的 v2 GPU 版本一致。本次 CPU 回归 **56 passed，0 failed，0 skipped（42.02 秒）**，见 [cpu_tests.xml](cpu_tests.xml)；详细准备结果见 [PREPARATION_RESULT.json](PREPARATION_RESULT.json)。采集后处理链路尚未经真实 E16 GPU rollout 验证，这正是 pilot 的目的。

目标：`loop / share-space-01e / computing-cluster-01e-02`，`N6lS.Iu.I10.1` 单 worker、1 GPU/22 vCPU/230 GiB，SPOT/NORMAL，运行上限 **3600 秒**，另 30 秒终止宽限；零自动重试，不自动提交 full。GPU 型号必须在 worker 内实测，不由规格名推断。排队时间不在执行上限内。

唯一输出目录：`/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1`。

精确镜像、AFS、启动命令、协议、提交前后检查见 [PLANNED_SUBMISSION.json](PLANNED_SUBMISSION.json)。`loop-cluster-operations` 要求对此具体目标另行确认；本次使用上方新的明确授权，并非扩大此前 v2 单卡 20 分钟授权。

真正完成 pilot 后仍需审阅产物，并独立申请 12 tasks × 3 initial states 的 full 数据采集；不因一个 pilot 相关系数为正就开始 adaptive prior/sigma、dynamic N 或声称加速。
