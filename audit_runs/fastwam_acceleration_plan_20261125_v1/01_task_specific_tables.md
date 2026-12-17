# 01 · 每任务一张 terminal97 表

目标是在每次 plan 都用 **97 次 action block 计算**的条件下，比较按 RoboTwin 任务选择一张专属表与全任务共用一张表。若专属表能维持 SR，后续再判断它能否把预算进一步降下来。

## 现有证据

旧实验在 12 个任务、142 个离线状态上比较过原 ACS。全局表汇总了 36 个标定状态，每任务表只用本任务一条轨迹的 3 个状态。两边沿用相同的每层固定额度。165 次档的前 8 动作平均 RMSE 为共享表 **0.003012**、专属表 **0.003099**，专属表高约 **2.88%**，只在 3/12 个任务改善。旧 G75 的 97 次档为共享表 **0.058979**、专属表 **0.058000**，专属表低约 **1.66%**，任务级 bootstrap 区间跨零。旧实验只测动作代理误差。新版 terminal97 的 97 次预算由首末步刷新保护、首三层第二步刷新和全局总额度共同约束，层与层之间可以重新分配预算。需要在这个版本里重新检验表的专属性。[旧任务表协议](../task_specific_acs_20261028_v1/PROTOCOL.json) · [旧结果](../task_specific_acs_20261028_v1/results/RESULTS.json) · [当前 terminal97 定义](../corrected_budget_frontier_20261108_v1/REPORT_ZH.md)

第一批覆盖现有 12 任务和 4 个在旧 12 任务之外的任务。后四项已有原生 RoboTwin 场景准入、环境和固定 97/165 小样本记录，可以复用执行框架。旧 pilot 每任务 2 个场景，两组在合计 8 个场景上均为 6/8，仅用于检查框架与覆盖。[扩展任务小样本](../cross_task_budget_pilot_20261119_v1/results/REPORT_ZH.md) · [原 12 任务清单](../corrected_budget_sr_20261109_v1/TASKS.json)

| 首批扩展任务 | 本地演示元数据中的候选块 | 代表 episode |
|---|---:|---:|
| move_playingcard_away | 16 | 8020 |
| press_stapler | 41 | 20520 |
| stamp_seal | 53 | 26520 |
| turn_switch | 54 | 27020 |

候选块来自本地 RoboTwin 2.0 演示的 episode 指令。准备时从每个候选块的多条轨迹核对任务语义、动作及三路视频，写入任务到数据块的映射。RoboTwin 环境任务名作为专属表的索引。LeRobot parquet 的 `task_index` 解析为语言指令后才可用于辅助核对，不能直接拿来索引环境任务。第二批按本地 RoboTwin 评估任务清单扩展，在进入该批前锁定有演示、原生专家可解和能重建的任务名单。报告每个任务的纳入状态与原因。[本地数据清单](../robotwin_h64/dataset_file_inventory.json) · [扩展任务资产与原生判据](../cross_task_budget_pilot_20261119_v1/TASKS_ZH.md)

## 数据与对照

1. 每任务抽 **8 条独立标定演示**和 **6 条独立离线验证演示**。每条取最接近 10%、50%、85% 序列位置的合法 stride-8 帧。首批 16 个任务对应 **384 标定状态、288 验证状态**。按 episode 做切分，全程等权聚合。排除旧标定、旧离线试验及 pilot 输入涉及的 episode 或场景。锁定选择 seed、具体 episode/frame 和资料哈希。闭环探索和最终确认另用两批独立初始 seed。四批数据不互换。
2. 用完整动作去噪路径采集每个状态的 **30 层 × 10 步 × 10 步** residual cosine，校验一次 observer 路径与同初噪 native Full 的动作等价性。固定 checkpoint、归一化、三路图像、提示词、预处理、H32、每 plan 执行前 8、10 步、sigma_shift=5 和噪声生成口径。聚合时先平均轨迹内出样点，再平均轨迹。共享表对任务等权。
3. 主比较使用相同约束从三种来源建表。**冻结共享 97**保留目前部署表。**新共享 97**用新标定池里的 16 任务建一张表。**任务专属 97**对每任务用其 8 条标定演示建一张表。选相同样本数的诊断对照再加 **共享 97 等样本**，从预先定好的 8 个任务各选 1 条标定轨迹，共 24 状态。这能检查共享表是否主要受益于更大的标定池。新共享表与任务专属表的差异检验是否值得分任务，冻结共享表衡量相对现状的净收益。固定 165 与 Full300 作为闭环 SR 和速度参考。
4. 全部新 97 mask 使用同一 `solve_schedule` 调用。保留 coverage，固定首末步 30 层全部刷新，第二步前 3 层刷新，其他格点由总预算优化。用同一版本的 solver，`layer_counts=None`、`step_weights=None`、`prefix_layers=3`、`require_step_coverage=True`、`terminal_anchor=True`、`require_optimal=True`。锁定 solver 约束、目标、版本和产物哈希。每张表检验 `bool[10,30]`、`True=skip`、`(~mask).sum()==97`。把约束放宽的试验留给独立分支。[求解器](../acs_allocation_20261101_v1/schedule_solver.py) · [现有 terminal 求解调用](../corrected_budget_frontier_20261108_v1/prepare_schedules.py)

## 实施顺序

| 阶段 | 具体工作 | 完成标准 |
|---|---|---|
| 准备 | 复用 `global_dynamic_cache_20261025_v1/decode_data.py` 的 LeRobot 解码和 `full_trajectory_similarity_20261121_v1/run.py` 的 Full observer。封存任务映射、数据划分、采样位置及输入哈希。 | 16 个任务都完成校准和离线验证清单。核对对照使用相同输入和噪声。 |
| 离线 | 在 288 个验证状态评估三个 97 主分支、等样本共享诊断和 165，与同输入 Full300 比较前 8 动作 RMSE、P95、任务均值及 mask 差异。 | 逐任务暴露退化和尾部错误。离线误差用于理解差异，闭环任务不按误差或结果删减。 |
| 闭环试跑 | 先跑交接、挂杯、开笔记本、开微波炉和 4 个新增任务。每任务 4 个新场景。每场景跑冻结共享、新共享和任务专属三个 97，共 **96 条**。完全相同的 mask 在同一场景可复用已核验记录。 | 确认任务索引表、mask 调用计数、热身与重放一致性。逐场景对齐起始 RGB、proprio、物体位姿、指令和随机状态。 |
| 闭环确认 | 进入确认前冻结方案，在 16 个任务各 10 个新的 canonical 场景上测三个 97 与固定 165，共 **640 条**。需要全量 Full300 参照时配对增加 160 条，由测速计划统一执行、共享结果。 | 列出全部任务、含原生专家准入和执行失败的登记。输出每任务配对胜负、旧 12 与新增 4 独立汇总及跨场景、跨任务的不确定性。 |
| 扩规模 | 在扩展任务清单上先用 8 条标定演示/任务建专属表，保持参数锁定，再每任务独立抽验证演示和闭环场景。 | 分别报告已见标定任务与完全无专属标定时回退共享表的结果。 |

离线实现需要新增任务选择入口，从每个状态的任务名选 mask。闭环运行优先复用 `cross_task_budget_pilot_20261119_v1` 的场景准入、runner 和恢复能力。其 `common.masks()` 现在按调用次数索引，因此需要在新实验中切换为 `(arm, task)` 或 mask 哈希索引，让三个 97 表共存。运行时分任务编译，并用独立作用域缓存图。用 A/B/A 重放确认切换不会遗留某次 plan 的缓存。新 canonical 场景由 expert 可解和可重建决定，所有分支用同一个 canonical ID。闭环分支顺序按固定 seed 交错。共享表作为任务名未知时的回退。[当前 mask 索引](../cross_task_budget_pilot_20261119_v1/common.py) · [现有固定预算执行入口](../cross_task_budget_pilot_20261119_v1/README_ZH.md)

## 运行入口和产物

在新目录 `audit_runs/task_terminal97_compare_v1` 实现下列命令接口。沿用现有 `runtime_env.sh` 和 `launch_local.py` 的单卡启动、按 attempt 记录和断点续跑约定，将路径、模板和封存文件指向新目录。

```bash
cd audit_runs/task_terminal97_compare_v1
python prepare_inputs.py --tasks core12+expansion4 --cal-episodes 8 --val-episodes 6
bash runtime_env.sh collect_residuals.py --split calibration
python prepare_schedules.py --budget 97
bash runtime_env.sh evaluate_offline.py --split validation
bash runtime_env.sh launch_local.py screen_01
bash runtime_env.sh launch_local.py confirm_01
python analyze.py
```

`prepare_inputs.py` 的任务参数由映射清单解析。两次 `launch_local.py` 对应独立的 `screen`、`confirm` 场景清单，后者应在确认方案封存后启动。交付 `TASK_MAP.json`、`SPLITS.json`、`SCHEDULES.json`、`MANIFEST.json`、逐 plan 预算和耗时、逐 scene 结局、配对 `RESULTS.json` 与 `REPORT_ZH.md`。标定表和新 mask 属于离线产物，部署时只依据任务名加载对应的表。

## 判断是否继续

主结果是固定 97 下 **专属表对新共享表的配对 SR 差**，同时列相对冻结共享 97 的净胜、净负以及成功率区间。报告 warm 单 plan 延迟和完整 rollout 时间、plan 数、总调用数，以及进一步以 3 个百分点作为建议的非劣容差时，可信区间是否足以排除超过容差的 SR 下降。该容差在运行前冻结，场景内比较用配对结果，跨任务汇总按任务宏平均并按任务分层统计。试跑的 4 个场景/任务只支持工程验收和描述。确认区间太宽时补预定的独立场景。只有在多数任务中能维持 SR、趋向改善困难任务，并且部署加载与稳态开销可接受时，才把每任务表带入更低预算的试验。相同 97 次调用量下的价值主要来自 SR 差异，实际加速通过统一测速验证。
