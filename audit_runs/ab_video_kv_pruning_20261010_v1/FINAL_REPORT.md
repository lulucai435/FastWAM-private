# FastWAM A/B Video-KV 剪枝实验结果

实验已完成：SCO `pt-f2wtjydi`，H100 80GB，状态 SUCCEEDED，零重试。所有模型推理、校准、单位测试和统计汇总均在 SCO worker 上完成；生产模型文件未改动。

**结论：离线 Action-Q 原型方法 B 的动作保真度优于 K/V 多样性方法 A，但按 head 选择没有稳定优于 shared 选择。50% Video 保留率出现明显夹爪误差；回退到 keep=74 后，B 的最坏夹爪误差仍约 0.85，不能据此宣称稳健剪枝。B_shared 的尾部在这两档中更好。**

下表全部是**真实 FastWAM 的 reused episode holdout 结果**：episode 0 的 36 个状态仅用于校准，episodes 1、2 的 72 个已有状态用于确认，覆盖相同的 12 个任务；不是新状态或任务 held-out。H=32、N=10、E=10，误差相对同状态、同噪声的 plain full eager 输出，单位为归一化动作。

A 使用 alpha=0.5 的当前 Video K/V 余弦距离，medoid 起点加 max-min greedy；B 使用校准集冻结的每 head 四个 post-norm/post-RoPE Action-Q 原型评分当前 Video K。Shared 在每层共享所选索引。五种剪枝方法预算一致，所有方法保留全部 32 个 Action Q/K/V，Video prefill 完整，十步内 mask 固定。

## keep=49/98：主实验

| 方法 | H32 平均 RMSE | E10 中位 RMSE | E10 P90 RMSE | 最坏 E10 RMSE | 最坏 E10 夹爪 max_abs |
|---|---:|---:|---:|---:|---:|
| Full | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Random | 0.074097 | 0.057490 | 0.089875 | 0.252821 | 2.093750 |
| A_shared | 0.055248 | 0.034409 | 0.054535 | 0.233218 | 1.890625 |
| A | 0.061598 | 0.041290 | 0.080801 | 0.230301 | 1.871094 |
| B_shared | 0.013242 | 0.010538 | 0.015822 | 0.066558 | 0.535156 |
| B | 0.012066 | 0.008438 | 0.020916 | 0.103453 | 0.854492 |

## keep=74/98：预设回退，自适应次级结果

| 方法 | H32 平均 RMSE | E10 中位 RMSE | E10 P90 RMSE | 最坏 E10 RMSE | 最坏 E10 夹爪 max_abs |
|---|---:|---:|---:|---:|---:|
| Full | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Random | 0.039980 | 0.029626 | 0.055016 | 0.227691 | 1.875000 |
| A_shared | 0.027535 | 0.013828 | 0.031017 | 0.126561 | 1.036133 |
| A | 0.038902 | 0.023101 | 0.044043 | 0.231966 | 1.925781 |
| B_shared | 0.005782 | 0.004532 | 0.007858 | 0.020361 | 0.160156 |
| B | 0.007102 | 0.003712 | 0.011837 | 0.102977 | 0.851562 |

Full 与自身比较为零；独立 full-selector/null 检查见下文。keep=49 时 A、B 均触发实验前固定的大误差阈值，因此仅回退一次至 keep=74，没有运行 keep=25，也没有继续搜索。keep=74 的选择依赖主实验结果，不是新的独立确认集。

## 配对结果与尾部

下表为 E10 RMSE 的左方法减右方法；正值表示左侧误差更大。区间来自 worker 对 12 个任务分组的 2,000 次 bootstrap，条件仅限这些复用任务，不把 72 个状态当作 IID 样本，也不据此推断未见任务表现。

| keep | 配对 | 平均差 | 任务分组 bootstrap 95% 区间 |
|---:|---|---:|---|
| 49 | A − B | 0.040266 | [0.033083, 0.047563] |
| 49 | A − A_shared | 0.014280 | [0.004853, 0.021868] |
| 49 | B − B_shared | -0.000202 | [-0.002964, 0.002960] |
| 74 | A − B | 0.022411 | [0.015780, 0.030071] |
| 74 | A − A_shared | 0.011633 | [0.005283, 0.019499] |
| 74 | B − B_shared | 0.002669 | [0.000019, 0.005843] |

- A 的 head-specific 版本在两档均比 A_shared 平均误差更高。B 在 keep=49 的平均 E10 优势很小，区间跨零；keep=74 时 B 的平均误差反而比 B_shared 更高。
- B 的最坏夹爪误差两档均来自 `libero_spatial/task=2/episode=1/state=104/plan=9`（把桌中央黑碗放到盘子上）：0.854492 → 0.851562，增加保留量并未消除该异常。
- A 的最坏状态为 `libero_spatial/task=1/episode=2/state=97/plan=5`：夹爪误差 1.871094 → 1.925781，平均改善不保证最坏状态改善。
- B_shared 的最坏夹爪误差：keep=49 在 `libero_spatial/task=1/episode=2/state=98` 为 0.535156；keep=74 在 `libero_goal/task=1/episode=2/state=44` 为 0.160156。它仍未达到协议的低误差要求，不能叫做安全剪枝。

## 控制检查与实现范围

- **338 项最终动作 null 对照全部为零误差**：新 plain eager 对归档 eager、collector 对 plain eager、full selector 对 plain eager，以及计时重复对同方法。整个实验关闭 compile，没有把 eager-vs-compiled 差异算作剪枝误差。
- **72 项真实 QKV 对照通过**：三层 × 六种模式 × 两种 dtype × 两档预算。Compact KV 对相同选中索引的 dense 原始 mask 交集，FP32 最大绝对差 1.669e-6；BF16 最大绝对差 0.0078125、最大相对 L2 0.000411。
- 30 层运行时形状均已记录；Video K/V 为 [1,98,3072]，Action Q/K/V 为 [1,32,3072]，24 heads × 128。每次 replay 检查一次 selection、每层十次 attention、Action KV 完整保留、原始 mask 交集以及固定索引。
- 校准每层 360 次调用、1,440 个被观察的采样位置，reservoir=256，四个原型。原型在确认集前保存并哈希，结束时哈希一致：`5e02236f94ded45d3cba100c2d9ef1f943bcaf8ec3f34e60c49b17fd6afa1033`。
- 无缺失 Q、mask mismatch、NaN/Inf 或 sham/null 失败。`FAILURES.md` 单独列出归一化动作范围诊断，Full 也有此类记录，不能据其直接判断物理饱和。
- 提供的六项单位测试全部通过，使用的是**合成 CPU 张量，并在 SCO worker 执行**；它们不是上面真实动作表的来源。

## 计时边界

同步 GPU 的单状态暖机后诊断：keep=49 的 A selection 约 75.55 ms，B 约 4.02 ms；各自 gather/mask/layout 约 40 ms，attention 约 22 ms。完整的两档六模式分项计时在 CSV 中。它们包含 eager/Python/synchronization 开销，样本少，不构成端到端加速证据。keep=49 实际保留 81/130 mixed keys；keep=74 保留 106/130，均不能等同墙钟加速。

本轮没有训练、Video-DiT prefill 修改、相机路由、当前 Action-Q 动态选点、RoboTwin、closed-loop SR 或 sparse-kernel 优化。观测相似度不证明功能性或因果冗余；本结果只说明这些固定预算选择方法在复用冻结状态上的动作偏差。

## 可复核文件

- [冻结协议](PROTOCOL.md)、[执行源码及输入清单](results_v1/SOURCE_MANIFEST.json)、[配置](results_v1/config.yaml)、[提交计划](SCO_JOB_PLAN.json)。
- [原型](results_v1/calibration_query_prototypes.pt)、[原型元数据](results_v1/calibration_query_prototypes.metadata.json)、[校准状态](results_v1/calibration_state_ids.json)、[确认状态](results_v1/confirmation_state_ids.json)。
- [逐状态误差 CSV](results_v1/frozen_action_errors.csv)、[分任务统计及配对 bootstrap](results_v1/summary.json)、[selection/gather/attention 计时](results_v1/selection_cost.csv)。
- [失败与范围诊断](results_v1/FAILURES.md)、[null 对照](results_v1/null_controls.csv)、[真实 QKV 对照](results_v1/real_qkv_controls.json)、[预算触发依据](results_v1/RETENTION_GATE.json)、[完成标记](results_v1/COMPLETE.json)、[产物完整性复核](VERIFICATION.json)。

结果 CSV 共 864 行，72 状态 × 6 方法 × 2 预算；每行对应的真实动作、dense reference 和选择索引保存在 `results_v1/actions_and_masks/`。完整的 mean/median/P90/worst（含 H32 与 E10 夹爪误差）均保存在 summary.json。
