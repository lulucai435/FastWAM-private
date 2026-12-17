# 固定世界—动作聚类预算：新场景 rollout 验证

状态：已完成30/30条、6/6个场景。聚类、fixed97、cold97、fixed165均3/6，random2/6；聚类没有新增救回，实际推理更慢。最终结果见 [results/REPORT_ZH.md](results/REPORT_ZH.md)。最后两条对照在另一张同型号H100完成，严格同卡耗时比较见 [28条快照](PROGRESS_28_ZH.md)。

运行中的逐 rollout 结果会写入 [results/REPORT_ZH.md](results/REPORT_ZH.md)。启动记录见 [LAUNCH.json](jobs/local_20261115_01/LAUNCH.json)。

任务 handover_block、hanging_mug 各 3 个新场景，种子从 7300000 顺序扫描，仅以原生专家可执行性准入。所有 6 个场景先冻结，随后执行 30 个预定 rollout，不按策略成功率换场景。

五个控制臂：固定 97；首 plan 165、后续 97；固定 165（global50）；首 plan 165、后续以训练比例 11/32 随机选高；首 plan 165、后续由冻结的世界—动作聚类门选择 97/165。首 plan 无历史，因此 165 是固定冷启动，不计为学到的动态选择。

每次计划共享前 30 个 action block，预算决定后只执行剩余后缀。所有方法共享 eager ACS 后端，动态臂的真实延迟包含视频 QKV 观测、动作注意力读出、CPU 决策与数据传输。此版可能有信号开销，不将少 block 自动当成实测加速。

模型全程固定：使用 32 个历史开发状态训练的 681 维特征、训练标准化／PCA3、3 个簇，阈值 0.5。新场景不能参与本轮改阈值或重新训练。

查看 jobs/PROGRESS.json、jobs/CURRENT_CASE.json 与 runs 下日志。每个完整 rollout 自动刷新结果；每场景五臂完成后产生配对成功矩阵、实际 block 数、高预算比例与延迟。6 个场景是小规模前瞻验证，不是最终大样本结论。
