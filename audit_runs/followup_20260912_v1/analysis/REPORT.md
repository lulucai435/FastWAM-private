# Fast-WAM follow-up feasibility audit

## 结论

三个现象在扩展样本中总体保留，但 matched-interval 消融**不支持真实上一计划内容有跨任务稳定优势**。因此不能把 warm 对 cold 的显著收益主要归因于真实 tail，本次停在 feasibility audit，不推进 predictor。

- A：12/12 任务的 prefix-4 中位 RMSE < .1，短前缀冗余普遍存在；完整 tail 仍出现明显偏离，不能统一直接复用。
- B：NFE2/4 的 warm 对 cold 平均 overlap 误差下降 43.6%/38.0%，两档状态胜率均约95%；任务平均收益分别在12/12、11/12任务成立。例外是 libero_10/task0 的 NFE4。
- C：δ=.01 时 N* 跨2–10，中位4、IQR3，12/12任务内部存在不同 N*；不同控制状态需要的采样预算确实不一致。
- Matched：true 对 zero 在 NFE2 的均值仅低 2.0%，NFE4 却高 19.0%；任务均值胜出仅 6/12、4/12。true 同时胜过 shuffled 和 zero 的状态占 64.3%/67.8%，不是一致成立。
- 缩短区间的贡献不可忽略：zero prior 单独就比普通 cold 降误差 42.5%/47.9%。真实内容对 shuffled 的整体均值更好，但两档都只有8/12任务均值受益，任务级 bootstrap 区间均跨零。
- 失败更集中于事后 stale 指标较高的状态；不是一一对应，也不能据此建立在线判别器或作因果断言。

## 范围与结论依据

固定选择每个 suite 的 task0/1/2，共 12 个任务、37 个 episode（成功 36）。task0 复用已完成的 pilot；task1/2 是本次新增，不按效果筛选任务。
A 使用全部 545 个对齐重规划转换；C 使用 295 个控制状态；B 和 matched-prior 消融使用其中有真实前序 tail 的 258 个状态，每个 NFE 完全配对。

所有环境动作均来自 σ=1、NFE=10 的正常 Fast-WAM 输出；warm/prior 消融不控制环境。权重未训练或修改，未实现 Video-DiT predictor。这里只检验相对 full-NFE 输出的近似误差，不代表低 NFE 闭环成功率。

## A：旧计划冗余与轨迹偏离

按状态加权：prefix-4 RMSE 均值 0.0671、中位数 0.0319；full-tail 均值 0.1297、中位数 0.0409。prefix-4 < 0.1 的转换占 89.5%（描述性阈值，不是控制安全阈值）。
12/12 个任务的 prefix-4 中位数低于 0.1；不能由低中位数推导所有状态都可直接复用。

| task | episodes / success | A prefix-4 mean / median | A full-tail mean | C N* median [min,max], δ=.01 |
|---|---:|---:|---:|---:|
| libero_10/0 | 3 / 3 | 0.0523 / 0.0262 | 0.1020 | 3 [2,8] |
| libero_10/1 | 4 / 3 | 0.0688 / 0.0427 | 0.2650 | 3.5 [2,10] |
| libero_10/2 | 3 / 3 | 0.0548 / 0.0323 | 0.0710 | 4.5 [2,9] |
| libero_goal/0 | 3 / 3 | 0.0774 / 0.0381 | 0.0720 | 4 [3,8] |
| libero_goal/1 | 3 / 3 | 0.0730 / 0.0383 | 0.0768 | 3.5 [3,9] |
| libero_goal/2 | 3 / 3 | 0.0597 / 0.0365 | 0.0998 | 5.5 [3,10] |
| libero_object/0 | 3 / 3 | 0.0689 / 0.0239 | 0.0628 | 3.5 [2,8] |
| libero_object/1 | 3 / 3 | 0.0719 / 0.0348 | 0.0774 | 4 [2,10] |
| libero_object/2 | 3 / 3 | 0.0371 / 0.0209 | 0.0663 | 3.5 [2,10] |
| libero_spatial/0 | 3 / 3 | 0.1754 / 0.0646 | 0.1432 | 6 [4,9] |
| libero_spatial/1 | 3 / 3 | 0.0569 / 0.0273 | 0.0797 | 4 [3,10] |
| libero_spatial/2 | 3 / 3 | 0.0690 / 0.0304 | 0.0736 | 4 [3,10] |

每条 episode 的全部重规划转换均可在下图追踪；实线 prefix-4，虚线 full overlap tail。

![A trajectories](A_trajectories.png)

## B：σ=.75 的 true-tail warm start 对比同 NFE cold start

| scope | NFE | cold overlap RMSE | warm overlap RMSE | reduction | warm wins |
|---|---:|---:|---:|---:|---:|
| all | 2 | 0.0210 | 0.0118 | 43.6% | 95.0% |
| all | 4 | 0.0136 | 0.0084 | 38.0% | 95.0% |
| libero_10 | 2 | 0.0205 | 0.0118 | 42.3% | 91.4% |
| libero_10 | 4 | 0.0130 | 0.0102 | 22.0% | 91.4% |
| libero_goal | 2 | 0.0177 | 0.0094 | 47.1% | 98.4% |
| libero_goal | 4 | 0.0113 | 0.0053 | 52.9% | 98.4% |
| libero_object | 2 | 0.0255 | 0.0134 | 47.4% | 93.7% |
| libero_object | 4 | 0.0163 | 0.0099 | 38.9% | 92.1% |
| libero_spatial | 2 | 0.0203 | 0.0127 | 37.2% | 96.8% |
| libero_spatial | 4 | 0.0139 | 0.0081 | 41.7% | 98.4% |
| libero_10/0 | 2 | 0.0208 | 0.0152 | 26.9% | 90.5% |
| libero_10/0 | 4 | 0.0125 | 0.0146 | -16.8% | 85.7% |
| libero_10/1 | 2 | 0.0215 | 0.0110 | 48.7% | 92.9% |
| libero_10/1 | 4 | 0.0141 | 0.0103 | 27.1% | 89.3% |
| libero_10/2 | 2 | 0.0189 | 0.0095 | 49.6% | 90.5% |
| libero_10/2 | 4 | 0.0121 | 0.0056 | 54.0% | 100.0% |
| libero_goal/0 | 2 | 0.0122 | 0.0066 | 45.5% | 100.0% |
| libero_goal/0 | 4 | 0.0084 | 0.0038 | 55.0% | 100.0% |
| libero_goal/1 | 2 | 0.0208 | 0.0124 | 40.2% | 95.2% |
| libero_goal/1 | 4 | 0.0140 | 0.0083 | 40.2% | 95.2% |
| libero_goal/2 | 2 | 0.0202 | 0.0091 | 55.0% | 100.0% |
| libero_goal/2 | 4 | 0.0117 | 0.0039 | 66.7% | 100.0% |
| libero_object/0 | 2 | 0.0235 | 0.0079 | 66.4% | 100.0% |
| libero_object/0 | 4 | 0.0121 | 0.0036 | 70.1% | 100.0% |
| libero_object/1 | 2 | 0.0221 | 0.0140 | 36.9% | 90.5% |
| libero_object/1 | 4 | 0.0152 | 0.0122 | 19.8% | 85.7% |
| libero_object/2 | 2 | 0.0310 | 0.0185 | 40.4% | 90.5% |
| libero_object/2 | 4 | 0.0215 | 0.0140 | 34.7% | 90.5% |
| libero_spatial/0 | 2 | 0.0255 | 0.0190 | 25.5% | 95.0% |
| libero_spatial/0 | 4 | 0.0177 | 0.0127 | 28.2% | 95.0% |
| libero_spatial/1 | 2 | 0.0201 | 0.0123 | 38.6% | 100.0% |
| libero_spatial/1 | 4 | 0.0135 | 0.0067 | 50.6% | 100.0% |
| libero_spatial/2 | 2 | 0.0155 | 0.0072 | 53.8% | 95.2% |
| libero_spatial/2 | 4 | 0.0107 | 0.0052 | 51.6% | 100.0% |

## C：所需 NFE 并非固定

N* = 首个 full-horizon RMSE 严格低于 δ 的 cold NFE；候选 1–10 均重新覆盖完整 σ=1→0 区间，NFE10 与基准共用输出。阈值与 pilot 完全一致，仍是探索性数值阈值。

| δ | states | median [min,max] | IQR | tasks with >1 distinct N* |
|---:|---:|---:|---:|---:|
| 0.005 | 295 | 8 [5,10] | 0 | 12/12 |
| 0.01 | 295 | 4 [2,10] | 3 | 12/12 |
| 0.02 | 295 | 2 [2,9] | 1 | 12/12 |
| 0.05 | 295 | 1 [1,6] | 0 | 11/12 |

![C distribution](C_required_nfe_distribution.png)

![C trajectories](C_required_nfe_trajectories.png)

## Matched-interval prior 消融

同一个保存的当前观测、归一化 proprio、Gaussian noise、σ=.75→0、NFE=2 或 4 和逐步时间表，只改变 prior。true 为上个真实 full-NFE chunk 执行后剩余 tail；shuffled 为同任务配对样本的一一置换，要求不同 episode 且不同 chunk index；zero 全零。三者新增 suffix 均补零。置换保留同任务 prior 的完整边际分布，未按输出误差挑 donor。

每个状态独立重放正常 NFE10 作为同状态参考，并重算 cold2/4；参考与历史保存输出的最大 RMSE 为 0.00000000。三组调用实际 noise/initial state/timesteps/deltas 均保存并校验。cold 的 σ=1，只作为额外对照，不属于 matched-interval 三组。

| scope | NFE | D_true | D_shuffled | D_zero | true beats shuffled | true beats zero | true beats both |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 2 | 0.0118 | 0.0129 | 0.0121 | 75.6% | 75.6% | 64.3% |
| all | 4 | 0.0084 | 0.0092 | 0.0071 | 84.1% | 75.2% | 67.8% |
| libero_10 | 2 | 0.0118 | 0.0123 | 0.0112 | 75.7% | 74.3% | 64.3% |
| libero_10 | 4 | 0.0102 | 0.0097 | 0.0057 | 81.4% | 74.3% | 68.6% |
| libero_goal | 2 | 0.0094 | 0.0100 | 0.0102 | 69.8% | 81.0% | 66.7% |
| libero_goal | 4 | 0.0053 | 0.0049 | 0.0052 | 84.1% | 82.5% | 74.6% |
| libero_object | 2 | 0.0134 | 0.0151 | 0.0154 | 77.8% | 71.4% | 58.7% |
| libero_object | 4 | 0.0099 | 0.0128 | 0.0117 | 82.5% | 74.6% | 61.9% |
| libero_spatial | 2 | 0.0127 | 0.0142 | 0.0117 | 79.0% | 75.8% | 67.7% |
| libero_spatial | 4 | 0.0081 | 0.0091 | 0.0059 | 88.7% | 69.4% | 66.1% |
| libero_10/0 | 2 | 0.0152 | 0.0122 | 0.0105 | 66.7% | 71.4% | 61.9% |
| libero_10/0 | 4 | 0.0146 | 0.0098 | 0.0041 | 81.0% | 71.4% | 66.7% |
| libero_10/1 | 2 | 0.0110 | 0.0135 | 0.0122 | 78.6% | 78.6% | 64.3% |
| libero_10/1 | 4 | 0.0103 | 0.0102 | 0.0058 | 78.6% | 71.4% | 60.7% |
| libero_10/2 | 2 | 0.0095 | 0.0108 | 0.0104 | 81.0% | 71.4% | 66.7% |
| libero_10/2 | 4 | 0.0056 | 0.0092 | 0.0071 | 85.7% | 81.0% | 81.0% |
| libero_goal/0 | 2 | 0.0066 | 0.0068 | 0.0071 | 66.7% | 85.7% | 66.7% |
| libero_goal/0 | 4 | 0.0038 | 0.0040 | 0.0043 | 66.7% | 85.7% | 66.7% |
| libero_goal/1 | 2 | 0.0124 | 0.0113 | 0.0114 | 71.4% | 76.2% | 66.7% |
| libero_goal/1 | 4 | 0.0083 | 0.0054 | 0.0045 | 85.7% | 81.0% | 76.2% |
| libero_goal/2 | 2 | 0.0091 | 0.0120 | 0.0121 | 71.4% | 81.0% | 66.7% |
| libero_goal/2 | 4 | 0.0039 | 0.0054 | 0.0068 | 100.0% | 81.0% | 81.0% |
| libero_object/0 | 2 | 0.0079 | 0.0105 | 0.0179 | 90.5% | 71.4% | 66.7% |
| libero_object/0 | 4 | 0.0036 | 0.0046 | 0.0179 | 90.5% | 95.2% | 85.7% |
| libero_object/1 | 2 | 0.0140 | 0.0167 | 0.0126 | 66.7% | 76.2% | 52.4% |
| libero_object/1 | 4 | 0.0122 | 0.0183 | 0.0058 | 76.2% | 61.9% | 42.9% |
| libero_object/2 | 2 | 0.0185 | 0.0180 | 0.0155 | 76.2% | 66.7% | 57.1% |
| libero_object/2 | 4 | 0.0140 | 0.0154 | 0.0114 | 81.0% | 66.7% | 57.1% |
| libero_spatial/0 | 2 | 0.0190 | 0.0186 | 0.0165 | 60.0% | 65.0% | 55.0% |
| libero_spatial/0 | 4 | 0.0127 | 0.0111 | 0.0081 | 80.0% | 55.0% | 55.0% |
| libero_spatial/1 | 2 | 0.0123 | 0.0135 | 0.0099 | 85.7% | 66.7% | 61.9% |
| libero_spatial/1 | 4 | 0.0067 | 0.0088 | 0.0049 | 100.0% | 66.7% | 66.7% |
| libero_spatial/2 | 2 | 0.0072 | 0.0108 | 0.0090 | 90.5% | 95.2% | 85.7% |
| libero_spatial/2 | 4 | 0.0052 | 0.0076 | 0.0049 | 85.7% | 85.7% | 76.2% |

所有主距离为 overlap RMSE。全文 full-horizon、arm-only RMSE 和 gripper MAE 均保留在 CSV。

![Matched priors per task](D_matched_priors_per_task.png)

### 每个任务等权的敏感性检查

| NFE | macro D_true | macro D_shuffled | macro D_zero | macro D_cold | macro beats-both rate |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.0119 | 0.0129 | 0.0121 | 0.0210 | 64.3% |
| 4 | 0.0084 | 0.0091 | 0.0071 | 0.0136 | 68.0% |

任务级 paired mean delta 的 95% bootstrap 区间（重采样任务而非相关状态；小样本描述性不确定性）：

| NFE | difference | task-equal delta | 95% interval | tasks favor true |
|---:|---|---:|---:|---:|
| 2 | true-minus-shuffled | -0.001000 | [-0.002055, 0.000097] | 8/12 |
| 2 | true-minus-zero | -0.000203 | [-0.002465, 0.001633] | 6/12 |
| 2 | true-minus-cold | -0.009110 | [-0.010799, -0.007641] | 12/12 |
| 4 | true-minus-shuffled | -0.000740 | [-0.002286, 0.000890] | 8/12 |
| 4 | true-minus-zero | 0.001273 | [-0.002321, 0.004303] | 4/12 |
| 4 | true-minus-cold | -0.005217 | [-0.006589, -0.003530] | 11/12 |

### 失败状态是否表现为 stale plan

staleness 定义为真实旧 tail 与当前正常 full-NFE 参考的 overlap RMSE，是事后 oracle 诊断，不是可在线使用的标签。失败指 true 未同时严格胜过 shuffled 与 zero（平局也不算胜）。

| NFE | failures | stale median: failure / win | failure rate: top stale quartile / rest | Spearman stale vs (true−zero) / (true−shuffled) |
|---:|---:|---:|---:|---:|
| 2 | 92/258 | 0.0610 / 0.0344 | 61.5% / 26.9% | 0.036 / 0.012 |
| 4 | 83/258 | 0.1161 / 0.0314 | 66.2% / 20.7% | 0.248 / -0.025 |

上述分组统计支持 stale 与部分失败有关，但连续相关并不强，尤其 NFE2 接近零；不能把所有失败简单归类为 stale。NFE4 中 true 仍在75.2%状态胜过 zero，但少数较大退化使均值反转。以下为 true−zero 最大的五个实际状态（都来自最终成功的 baseline episode）：

| state | NFE | prior stale RMSE | D_true | D_zero | D_shuffled |
|---|---:|---:|---:|---:|---:|
| libero_10_task00_episode000_chunk0004 | 4 | 0.4162 | 0.1269 | 0.0042 | 0.1088 |
| libero_10_task01_episode001_chunk0004 | 4 | 0.3333 | 0.1049 | 0.0068 | 0.1091 |
| libero_object_task02_episode002_chunk0003 | 4 | 0.1157 | 0.1098 | 0.0142 | 0.0952 |
| libero_spatial_task00_episode001_chunk0005 | 4 | 0.7887 | 0.1477 | 0.0766 | 0.0902 |
| libero_goal_task01_episode002_chunk0007 | 4 | 0.1430 | 0.0855 | 0.0152 | 0.0142 |

![Staleness and prior advantage](D_staleness_vs_prior_advantage.png)

## 数据、复现与边界

任务、suite、global 汇总默认包括保留的所有成功和失败尝试；successful_only.json 提供仅成功 episode 的同口径敏感性分析。所有误差在归一化 action 空间，H=32、执行前缀10、重叠22、D=7、sigma_shift=5、原始检查点与统计文件不变。每个 episode 只在前8次重规划计算 oracle，不能外推到完整时序分布、整个 LIBERO 或真实机器人。

成功-only 检查没有反转主要结论：A full-tail 均值从 .1297 降至 .0823，说明唯一失败长轨迹影响了全量 tail 均值；B 两档收益仍为43.95%/39.00%；true 对 zero 仍为 NFE2 小幅好2.27%、NFE4 差17.19%。成功-only 仅筛选 focal episode，不重新置换 donor；不能解释成独立的新消融。噪声只用固定 seed42、donor 只用一次预定置换，未检验多噪声/多置换稳健性。

- [逐状态 matched 结果及 donor ID](D_per_state.csv)，[未同时获胜的状态](D_failure_states.csv)，[stale 诊断](D_staleness_summary.csv)。
- [A 每个转换](A_transitions.csv)，[B 配对状态](B_per_state.csv)，[C 每个状态/阈值的 N*](C_per_state.csv)。
- [A 任务/suite/global](A_summary.csv)，[B 汇总](B_summary.csv)，[C 汇总](C_summary.csv)，[matched 汇总](D_summary.csv)。
- [完整机器可读汇总](summary.json)，[仅成功 episode 的敏感性分析](successful_only.json)，[采样与重放独立验证](verification.json)。
- [代码、数据和产物哈希清单](analysis_manifest.json)，[集群提交与运行信息](reproduction.json)。

Raw roots: /data/ckpt/FastWAM/audits/20260912_034314/audit; /data/ckpt/FastWAM/audits/20260912_followup_v1/expansion; /data/ckpt/FastWAM/audits/20260912_followup_v1/matched.

本次未推进 predictor 实现。需先根据各任务 effect 与失败状态判断是否值得进入下一阶段；低 RMSE 本身不证明闭环成功率、latency 或端到端算力收益。
