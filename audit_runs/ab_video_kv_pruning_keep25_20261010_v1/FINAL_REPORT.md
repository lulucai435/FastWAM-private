# LIBERO A/B：keep25 与 keep49 完整对照

两档均已完成全部 72 个状态、六种方法，共 864 条结果。keep49 复用已完成的 `pt-f2wtjydi`，逐行核对与原始结果一致；keep25 由本次 SCO 任务 `pt-atj5cwtp` 补跑。用户明确要求补跑 keep25，覆盖了原先的自适应停止规则；本次不再按误差挑选保留率。

全部数字来自真实 FastWAM 冻结状态推理，H32/N10/E10，相对 plain full eager 的归一化动作误差。使用同一组 72 个 reused episode holdout 状态（episodes 1、2，同样的 12 个任务），不是新状态或任务 holdout。B 的四个每-head 原型直接复用 episode0 的 36 个状态校准结果，哈希一致，没有重新校准或调参。keep25 是看到原结果后明确追加的实验，不称为独立预注册确认。

| 方法 | keep49 H32平均RMSE | keep25 H32平均RMSE | keep49 E10中位RMSE | keep25 E10中位RMSE | keep49 E10 P90 | keep25 E10 P90 | keep49 最坏E10夹爪误差 | keep25 最坏E10夹爪误差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random | 0.0740965 | 0.114015 | 0.0574905 | 0.0933444 | 0.0898748 | 0.153266 | 2.09375 | 2.03906 |
| A_shared | 0.0552480 | 0.0964052 | 0.0344090 | 0.0668463 | 0.0545350 | 0.117850 | 1.89063 | 2.06250 |
| A | 0.0615978 | 0.0996710 | 0.0412896 | 0.0791222 | 0.0808009 | 0.134091 | 1.87109 | 1.88672 |
| B_shared | 0.0132417 | 0.0281529 | 0.0105383 | 0.0237761 | 0.0158215 | 0.0353503 | 0.535156 | 0.500000 |
| B | 0.0120659 | 0.0196917 | 0.00843806 | 0.0165081 | 0.0209162 | 0.0246488 | 0.854492 | 0.652344 |

B 在 keep25 下仍明显优于 A；并且这档预算下，B 比 B_shared 的平均误差、中位数和 P90 更低。E10 RMSE 的任务配对平均差 B−B_shared 为 −0.007055，12 个任务分组 bootstrap 95% 区间为 [−0.010478, −0.003588]。这仅描述复用任务上的条件差异，不把状态当作 IID 样本，也不推广为所有保留率的结论。

B 的最坏夹爪误差仍高于 B_shared：0.652344 对 0.500000。B 最坏状态为 `libero_spatial/task=2/episode=1/state=104`；B_shared 最坏状态为 `libero_spatial/task=1/episode=2/state=98`。A 与 A_shared 的最坏夹爪误差分别为 1.886719 和 2.062500。所有方法的中位误差都随更强剪枝增大，但最坏误差不一定单调变化；不能由低中位数或单个最大值下降宣称稳健剪枝。

keep25 的 150 项动作 null 对照全部零误差，36 项真实 QKV compact/dense-mask 对照通过：FP32 最大绝对差 2.861e−6，BF16 为 0.015625。原始 attention mask、全部32个 Action Q/K/V、每层十步固定索引均已检查。未发现缺失Q、mask不一致或NaN/Inf；归一化范围诊断单列于 FAILURES.md。另有6项合成CPU单位测试在SCO worker通过，不作为真实模型效果证据。

keep25 在每个 head 保留25个Video key和32个Action key，共57/130个mixed keys；完整Video prefill保持不变。这不是端到端加速测量。没有训练、相机路由、当前Action Q选点、RoboTwin、闭环SR或稀疏kernel优化。

- [两档合并逐状态 CSV](results_v1/combined_keep49_keep25_errors.csv)
- [分任务统计、全部误差指标和配对 bootstrap](results_v1/summary.json)
- [详细固定预算表](results_v1/REPORT.md)
- [计时 CSV](results_v1/selection_cost.csv)、[失败与范围诊断](results_v1/FAILURES.md)
- [协议变更](PROTOCOL.md)、[源码和输入清单](results_v1/SOURCE_MANIFEST.json)、[结果来源](results_v1/RESULT_PROVENANCE.json)
- [原型复用证明](results_v1/PROTOTYPE_REUSE.json)、[产物完整性核验](VERIFICATION.json)
