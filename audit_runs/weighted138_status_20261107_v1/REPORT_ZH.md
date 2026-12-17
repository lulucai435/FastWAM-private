# weighted138 SR：2026-11-07 状态核验

已完成 **98/120** 个新 rollout；分片0与2各40个完成，分片1完成18/40。当前原作业均为终态，不能继续使用11月5日保存的 RUNNING 快照判断还在运行。

平台只读核验：pt-zsxljg2t、pt-cj60vdz3 均 SUCCEEDED；分片1的 pt-naxb45zy、pt-u2uwplpv、pt-jpie1zbo 均 FAILED。控制器在11月5日15:22（北京时间）因分片1达到3次尝试上限而退出；分片2之后仍独立运行到16:43成功。

分片1第三次尝试从 handover_block 的 episode2 续跑到完成 episode7，之后在 episode8 通过数值预热后发生整worker突断。三次记录均无OOM计数增长，原分类为 preemption-consistent；平台describe未提供终止reason，故不能把这种本地推断写成平台确认。

| 分片1尝试 | job | 监控样本 | cgroup峰值GiB | OOM/max事件 |
|---|---|---:|---:|---|
| attempt1 | pt-naxb45zy | 206 | 38.10 | {"max": 0, "oom": 0, "oom_kill": 0, "oom_group_kill": 0} |
| attempt2 | pt-u2uwplpv | 7 | 10.11 | {"max": 0, "oom": 0, "oom_kill": 0, "oom_group_kill": 0} |
| attempt3 | pt-jpie1zbo | 184 | 43.97 | {"max": 0, "oom": 0, "oom_kill": 0, "oom_group_kill": 0} |

剩余22个固定场景：handover_block 的8、9；open_microwave 的0–9；put_bottles_dustbin 的0–9。恢复时保留已完成98条，只归档未完成episode的计划日志和视频，不替换场景、不按结果筛选。

## 相同已完成98个场景的对照

以下仅比较完全相同的98个scene/episode；不能将历史完整120个的分母与当前98个混比。冻结loader已核验98个新记录和240个历史记录的场景、运行配置、门禁、视频及来源指纹。

| 方法 | 每次规划动作层调用 | 成功/相同98场景 | SR |
|---|---:|---:|---:|
| qfixed_weighted_b138_cg | 138 | 86/98 | 87.76% |
| exchange1_cg | 138 | 86/98 | 87.76% |
| global50_cg | 165 | 91/98 | 92.86% |

目前weighted138与exchange138同为86/98，未显示闭环优势。相比global50少成功5个，计算量也较低；这是部分已完成样本，不能作为最终120场景结论。

| 任务 | weighted138 | exchange138 | global50 |
|---|---:|---:|---:|
| adjust_bottle | 10/10 | 10/10 | 10/10 |
| beat_block_hammer | 10/10 | 10/10 | 10/10 |
| blocks_ranking_rgb | 10/10 | 10/10 | 10/10 |
| click_alarmclock | 6/10 | 6/10 | 8/10 |
| handover_block | 8/8 | 7/8 | 8/8 |
| hanging_mug | 3/10 | 5/10 | 6/10 |
| open_laptop | 10/10 | 9/10 | 9/10 |
| place_a2b_left | 10/10 | 10/10 | 10/10 |
| place_burger_fries | 10/10 | 10/10 | 10/10 |
| stack_blocks_three | 9/10 | 9/10 | 10/10 |

差异主要在 hanging_mug（3/10、5/10、6/10）和 click_alarmclock（6/10、6/10、8/10）。weighted138在open_laptop比两对照多成功1个，在已完成handover8个中比exchange多成功1个。

另外单独报告完整9任务×10个场景的配对分析（completed_tasks/），避免把8个handover与10个其他任务混成宏平均。其weighted138−exchange为−1.11个百分点，任务→episode bootstrap探索95%区间[−7.78,+4.44]；对global50为−5.56个百分点，区间[−15.56,+2.22]。已完成任务子集并非预先独立验证集，这些区间不证明等效或非劣效。

这轮结果仍不能验证动态预算；候选是冻结静态138调用调度。时延来自不同GPU分配与不同轨迹，仅作描述，不能用于同机加速结论。

本审计没有提交、终止或修改旧作业。后续新恢复若被授权，应另存新操作目录，并只补齐22个缺失场景。

复算：`python audit_runs/weighted138_status_20261107_v1/audit.py`。原平台快照在platform/；完整来源指纹与缺失清单在SUMMARY.json；逐episode结果在partial/EPISODES.csv。
