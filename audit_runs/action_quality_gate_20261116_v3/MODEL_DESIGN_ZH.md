# 第三轮：共享候选质量监督

本轮只改变退出质量头的训练对象：从v2的97-only改成训练场景中真实97、真实165候选和可选普通97候选。模型对每一个候选使用同一函数q(当前状态,候选动作)，不输入budget身份。标签仍绑定实际执行过的来源动作及其固定97后续结局。

这样做结合v1的双候选监督与v2的完整特征。它不要求线上先算165：训练scene可以提供两种候选，留出scene决定是否升级时只把已产生的97动作输入质量头。留出scene的165质量、候选差和排序只用于付费后的选择或明确标记的离线诊断。

## 不变部分

- 三个输入家族phase_action、prefix_action、world_action。
- 前8动作112维、prefix2048维、world27648维；全部非恒定坐标与上下文×动作交互。
- 冻结v2 FullKernel/KernelLogistic，L2=0.1、训练scene等权、无类别平衡。
- 完整物理scene留一，来自同scene的普通候选一并排除；全部预处理训练折内拟合。
- 独立付费成对排序器使用与v2完全相同的训练对、差分RMS、kernel、反序增广及零截距。每个真实运行会与v2冻结排序输出逐状态核对，误差不超过1e-12。
- 主退出阈值0.5、排序阈值0.5；0.25/0.75仅完整描述，不参与候选挑选。
- low97成本97，获取两候选成本232，包括最终仍保留97的情况。
- 报告主模型augmented/world_action；进入新rollout须全体及后续plan净救回>0且保存状态平均block<165。探索候选按固定world→prefix→phase顺序；paired_only与辅助阈值不能替代。

两个数据模式：paired_only使用84个来源候选；augmented加32普通候选，共116个。将质量头训练样本加倍会同时改变该scene内的候选平均标签与相对普通样本权重；这是“统一真实候选监督”定义的一部分，scene总权重仍相等。不能将结果差异单独归因于标签数量。

## 新增诊断

分别记录q97、q165、同状态质量分差、共享质量头的成对排序准确率，以及独立付费排序器的准确率。实际控制仍使用独立排序器，不因诊断结果临时切换。q165不会进入获取判断。

记录每fold候选训练成功先验、低候选预测与先验的AUC/Brier，以及混合候选质量指标。保留LOSO以和v2直接对照；跨fold先验仍可能变化，所以不能把pooled AUC直接解释成信号反向准确。没有事后翻转、中心化部署或改阈值。

CPU单样本退出头与排序头计时沿用固定第一fold、5次warmup/30重复、请求单线程；不包括GPU读出/传输、动作生成或完整rollout。

## 执行

根agent先把新入口、冻结v2依赖与输入封存到本目录MANIFEST.json。CLI会校验所有列入清单的文件，且拒绝缺少自身或v2分析模块的清单。

```bash
.venv/bin/python audit_runs/action_quality_gate_20261116_v3/analyze_v3.py
.venv/bin/python audit_runs/action_quality_gate_20261116_v3/analyze_v3.py --supplement-root audit_runs/action_quality_gate_20261116_v2
```

默认输出本目录results_paired_only和results_augmented，支持--paired-root及--output。根agent完成封存前不运行真实拟合。test_analysis_v3.py只使用合成数据检查训练双候选监督、held-out高候选不可影响低质量、source高候选与共享上下文、场景隔离、ranker与v2一致、完整维度、退化回退和计算成本。

本轮仍是重复使用旧开发数据的实验，不是新rollout SR；当前固定97延续价值也不能自动替代反复动态决策后的闭环价值。若通过，仍须冻结候选后在新场景测实际SR与时延。
