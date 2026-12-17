# 05 · 固定 97、两种 165 和原版 FastWAM 测速

**要回答的问题**：在相同机器和观测下，实际部署的固定 97 与原版 FastWAM 各花多少毫秒？同为 165 次，联合优化执行表和原 Global50 的运行时及动作误差有何差异？

## 先对齐使用的执行表

| 测速臂 | 每 plan 实际重算 | 定义与状态 |
|---|---:|---|
| 原版 Full300 | 300 | 原始 FastWAM 的完整计算。记录原生入口及配套图优化入口，分开报告。 |
| 原 Global50 | 165 | 已冻结 mask `0ee838856939dce1…`。这是现有首 plan 升级实验所用的高档。 |
| 固定 `terminal97` | 97 | 已冻结 mask `1cb29bfe1cec4bf2…`。每层额度和重算位置联合优化，首末全刷新、第二步前三层刷新、每步至少一层重算。 |
| 新 `terminal165` | 165 | 复用固定 97 的求解器、校准矩阵、目标和全部约束，只把总重算额度设为 165。单独保存 mask SHA 和求解证书。 |

已有固定 97 和原 Global50 的速度数据。11 月 8 日对 8 个同批输入，动作循环为 **14.52 vs 24.00 ms**，完整 plan 为 **75.27 vs 85.86 ms**，97 在该批样本上的完整 plan 约快 **1.14×**。11 月 9 日另记录了 120 个闭环场景的平均规划毫秒 **34.68 vs 42.28**，可用于量级核对。历史 165 的 `g50_exchange1_weighted` 与 `g50_qfixed_weighted_b165` 用了别的目标或限制。要测当前联合优化方法在同预算下的表现，还应生成同 97 设置的 `terminal165`。[历史测速](../corrected_budget_frontier_20261108_v1/REPORT_ZH.md) · [历史闭环](../corrected_budget_sr_20261109_v1/results/REPORT_ZH.md)

## 准备

- 新建 `audit_runs/fixed_budget_speed_20261125_v1`。以 [已有测速入口](../corrected_budget_frontier_20261108_v1/run_experiment.py) 的输入解码、CUDA Event 与同步墙钟计时为基础。扩展固定候选表和原生 Full 的入口。新运行输出与旧运行隔离。
- 生成新 `terminal165` 时，复用 [同一个求解器](../acs_allocation_20261101_v1/schedule_solver.py) 和固定 97 的原 36 状态校准相似度。调用 `solve_schedule(sim, 165, layer_counts=None, step_weights=None, prefix_layers=3, require_step_coverage=True, terminal_anchor=True, time_limit_seconds=120., require_optimal=True)`。先用相同参数在 97 再求一次并核对已冻结的 97 mask SHA。记录实际优化器版本、目标值、状态以及每步调用数，165 生成后不根据测速输入再调表。
- 冻结 24 个输入，取历史开发输入的 8 任务 × 每任务同一 episode 的早、中、晚 3 个状态，可直接复用已有 `COHORT.json` 里有保存的图像、本体状态、指令和噪声。所有臂按输入哈希配对。另准备 [01](01_task_specific_tables.md) 中可用的新任务输入作为第二批拓展测速。
- 同一张空闲 H100 上用相同 checkpoint、bf16、相机拼图、H=32、replan=8、10 denoise、sigma shift=5、seed 42、batch=1。固定并记录 CUDA、驱动、torch/cuDNN、cudnn/编译开关、显卡时钟/功耗、CPU线程。速度应同时给出原版发布入口对比，以及所有臂共享相同 world prefill、prompt 缓存与编译图时的算法对比。

## 两级测速

| 范围 | 怎么测 | 输出 |
|---|---|---|
| 同输入重放，主速度结论 | 每次按随机种子交错四臂；每输入每臂至少 5 次 warmup，随后 20 轮配对测量。动作循环用 CUDA Event，完整 plan 用同步的 CPU 墙钟时间。计时起点在已解码的 CPU 观测，终点是 CPU 动作可用。 | 动作、world prefill、完整 plan 的 median / p90 / p95；逐输入时延比和按 episode 聚类区间。编译、图捕获、显存峰值单列。 |
| 同场景闭环，SR 与用户实际体验 | 先用交接、挂杯各 12 个已冻结场景做 4 臂，共 96 条。场景内轮换执行顺序，按实际轨迹顺序推理。若要加新任务，沿用 [01](01_task_specific_tables.md) 预先冻结的任务和场景。 | SR、救回/退化、每 plan ms、实际 plan 数、全轨迹的 model/selector ms、整条轨迹墙钟与超时处理。两种路线可能在不同时间结束，整条时间和固定输入延时分开。 |

闭环阶段可先出 **48 条**的小批结果（每任务 6 场景 × 4 臂），再跑剩下 48 条。优先完成离线固定输入测速；原 120 的闭环 SR、相同场景的首 plan 结果都可复用，节省重复的大规模闭环。四臂同批墙钟结论以当前同机重跑为依据。

若还要测已在用的「首 plan 165，其余 97」，先从每个测速 episode 取连续 3 个观测，按真实顺序重放 `[原 Global50, terminal97, terminal97]` 和 `[terminal97, terminal97, terminal97]`。两张图都预热，计入路由开销并核对缓存隔离。报告同一序列上首步和后两步的时延，比直接从四个独立固定策略的均值外推更接近实际运行。整条轨迹的 SR 和 plan 数另取 [04](04_first_plan_every_scene.md) 的闭环结果。

新入口准备好后，按以下顺序执行。参数沿用已有重放测速入口的命名：

```bash
RUN=audit_runs/fixed_budget_speed_20261125_v1
.venv/bin/python -B "$RUN/prepare.py"
.venv/bin/python -B "$RUN/run_experiment.py" --attempt local_01 --validate-only
.venv/bin/python -B "$RUN/run_experiment.py" --attempt local_01 --rounds 20 --warmup 5 --action-repeats 3
```

闭环复用 [原配对运行器](../within_task_state_timing_20261124_v1/runner.py)，在本实验目录实现按冻结四臂常驻 mask 的入口。产物包括 `SCHEDULES.json`、`MANIFEST.json`、`LATENCY_RAW.csv`、`REPORT_ZH.md` 和完整时延对 SR 的散点表。

## 验收与解释

- 从实际 action layer 计数验证 300/165/97/165，检查图重放与新输入可复现，无缓存状态串用。测速期间编译和 graph capture 计数应保持不变。把日志 I/O、视频和仿真从同输入速度测量中分离。
- 用同一后端的 Full 动作作为质量参考，另报前 8 动作 RMSE、尾部误差。97 次重算占完整 300 的约 32%，完整 plan 加速取决于视觉计算、输入传输和内核开销。
- 每项速度比标注基准臂和计时起止。按场景统计的成功率决定方案能否进入后续加速比较。若新 165 相对原 Global50 速度相近而 SR 更差，动态策略继续保留原 Global50 高档。周期性切换预算的速度最后用实际混合执行测量，不把单独四臂的数字直接当成动态策略的实测。
