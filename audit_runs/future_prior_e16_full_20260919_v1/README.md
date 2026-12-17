# E16 full：已完成并复核

`pt-zoi68f2m` 于2026-09-19 **23:24:01 +08:00 SUCCEEDED**，运行32分02秒、零重试。
12 tasks × 3固定初始状态全部完成：36 episodes、408 plans、372 transitions、1488行seed residual。
33成功、3失败全部纳入；真实硬件为单H100 80GB HBM3。
三个阶段均正常退出，全部原始plan/latent/CSV与统计、对照已复算通过，三张图已查看。

**[完整结果与科学结论：RESULTS.md](RESULTS.md)** / [复核记录](RESULT_RECHECK.json)。
主指标rho=0.470561，task-demeaned=0.400126，AUROC=0.748277；
错配future后关联明显消退，seed排名稳定。支持本E16数据集上的可靠性信号，
但task间不一致，尚无held-out/闭环验证，不宣称adaptive安全或加速。

收取复核脚本：[recheck_results.py](recheck_results.py)，只读、CPU、冻结源不变；
已在pilot和full产物上验证通过，包括独立距离/AUC/AP和全部统计、错配复算。

## 提交记录（历史）

用户针对 36 episodes / 原池单卡 SPOT / 最多 4 小时 / 无自动重试的提案回复“授权”。
2026-09-19 **22:49:42 +08:00** 创建任务 **`pt-zoi68f2m`**，display name
`fastwam-future-prior-e16-full-0919-v1`。首次 describe 为 INIT、worker Pending；
命令、镜像、单卡申请、原池、用户 PV_AFS 挂载与零重试均与冻结计划一致。
后续查询转为 STARTING，worker 已变为 Running，并建立了唯一输出目录。
实际 GPU 型号和采集步数仍待 `runtime.json`/阶段日志确认，不由 worker Running 推断。
详见 [submission.json](submission.json) 与 [AUTHORIZATION.md](AUTHORIZATION.md)。
计划文件保留历史准备状态；冻结源码和 pilot 产物不修改。

pilot `pt-rt34m55o` 已完成并复核，见 [pilot RESULTS.md](../future_prior_e16_pilot_20260919_v1/RESULTS.md)。
技术前置条件通过不等于科学假设成立；不根据 pilot 修改指标或阈值。

本任务采集 4 suites × task0/1/2 × 固定初始状态0/1/2，共 **12 tasks、36 episodes**。
包含失败 episode，不以成功为条件补采，不把 pilot 重复计入 full 统计。
沿用 pilot 的同一份 204 文件冻结源码、模型资产、N10/E16、四个固定 probe seeds、
e_K4<0.1 阈值，以及完整三指标/MI/seed/drift/错配/任务内分析；不修改控制动作。

已授权资源：原 `loop / share-space-01e / computing-cluster-01e-02`，
`N6lS.Iu.I10.1` 单 worker / 单 GPU、22 vCPU、230 GiB，SPOT/NORMAL；
执行上限 **4 小时**，另 30 秒终止宽限，零自动重试。实际 GPU 必须在 worker 内核验。
唯一输出：`/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1`。

命令、镜像、AFS、源代码及已完成 pilot 哈希见 [PLANNED_SUBMISSION.json](PLANNED_SUBMISSION.json)。
根据 `loop-cluster-operations`，本次使用对 full 的独立明确授权，不扩展此前 pilot 授权。
提交前验证了完整源清单、v2 及 pilot 真实产物、12-task 覆盖和资产清单；没有重复 full
任务，唯一输出目录不存在。原池即时报告 11 张 SPOT 空闲卡，不保证分配或排队时间。
无自动重试或额外任务；完整科学结论仍需所有 episode、GT、表/controls/图收取后审阅。
