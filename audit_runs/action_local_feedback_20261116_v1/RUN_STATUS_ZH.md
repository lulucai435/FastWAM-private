# 局部物理反馈实验：运行入口

2026-11-17 已启动本地 H100 实验，attempt 为 `local_20261117_01`。这是独立后台进程，采集结束后自动执行已封存的分析并生成中文报告，不需要再次提交 SCO。

最新状态以 [jobs/PROGRESS.json](jobs/PROGRESS.json) 为准；启动凭据为 [jobs/local_20261117_01/LAUNCH.json](jobs/local_20261117_01/LAUNCH.json)，主日志为 [jobs/local_20261117_01/worker.log](jobs/local_20261117_01/worker.log)。启动时 supervisor PID 为 37087。

## 本次实际执行什么

| 已有开发状态 | 已知来源差异 | 共同前缀 | 独立短重放 |
|---|---|---|---|
| handover_block，scene3，plan1 | 165 能救回 | 上一 plan 为165 | 97、165、重复97 |
| hanging_mug，scene8，plan6 | 165 能救回 | 6个97 plan | 97、165、重复97 |
| hanging_mug，scene3，plan10 | 165 造成伤害 | 10个97 plan | 97、165、重复97 |

每次重建原生场景并重放保存的共同前缀，再执行对应候选的前8个动作。无需加载 WAM 权重或重新生成动作。GPU 用于原生 SAPIEN 渲染和机器人规划器；逐物理步采集实际接触、物体位姿和速度、实际关节状态及原生目标几何。记录命令与实际量的区别，不自动把接触、松手或目标距离变化当成好坏标签。

两种任务的前缀预检查已通过：初始场景、共同前缀和分叉点的输入图像及 proprio 与原记录严格一致。37项合成测试通过（采样11、重放9、分析17）。检查凭据见 [jobs/PRELAUNCH_CHECKS.json](jobs/PRELAUNCH_CHECKS.json)。

## 结果与恢复

全部9次短重放完成会写 `jobs/COLLECTION_COMPLETE.json`；自动分析成功后才写 `jobs/COMPLETE.json`，并生成 `results/RESULTS.json` 与 `results/REPORT_ZH.md`。分析会比较三分支的前状态，以及两次97的完整物理轨迹，随后描述97/165差异相对重复97差异的大小。只有一次重复，不能当作噪声分布或显著性检验。

每个子运行最长900秒。发生错误会保留失败日志和可用的部分物理状态，并停止当前批次，不能把未完成结果当作有效标签。完整结果可断点续跑；中断分支会归档后重新执行，完整分支不会重复。恢复使用新的 attempt 名称，通过 `runtime_env.sh launch_local.py <新attempt>` 启动；若原进程仍活跃，启动器会拒绝重复启动。

本轮使用的是三个已知结果的开发状态，未训练新评分器，也不产生新的完整 rollout SR。局部量是否具有有效质量语义，需要看实际结果后解释；不能直接继承旧 rollout 的成功/失败标签。

冻结采集清单：`a002db00c7e8d3ba299aa54978cec7d374376debdc1bfd1607f67afa639ceed8`。采集与分析代码、协议及来源文件均已封存，运行期间不改变规则。
