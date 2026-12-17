# 第四轮：同一个候选质量函数的显式成对监督

本轮在v3的真实97/165共享质量监督上，增加同状态候选之间的训练约束。旧模型、数据、预算表、特征和结果不改动。CPU复用42对状态及可选32普通97候选，没有新的GPU推理或环境结局。

## 一个质量函数，两种训练损失

候选函数为 `q(s,a)=sigmoid(eta(s,a))`。完整v3核映射与数值秩阈值不变；在训练Gram保留空间中写作 `eta=b+X beta`。质量头始终同时训练真实97、真实165及可选普通97来源动作，并按场景给绝对BCE等总权重。

仅在训练场景中97/165结局不同的配对上，记 `d_i=X_high-X_low`、`z_i=y_high`。成对项使用 `BCE(z_i, sigmoid(d_i beta/tau))`。候选BCE与成对BCE各自按scene等权并归一。固定目标是：

`L = scene_weighted_candidate_BCE + 1 * scene_weighted_pair_BCE + .5*.1*||beta||²`。

截距不正则化，并在成对差中严格消除。没有预算身份输入，没有额外独立质量网络，成对项更新的正是退出使用的同一个单候选logit。

## 两个预定变体

- `raw_pair`：tau=1，作为未经尺度处理的成对损失对照。
- `rms_pair`：tau为所有discordant训练对的一个全局scene等权RMS，即 `sqrt(sum_i w_i ||d_i||²)`。这是预定主变体。

不使用逐pair单位归一化、不做梯度匹配、不搜索lambda或正则化。lambda固定1，L2固定0.1。如果没有训练discordant pair，或所有保留空间差异使RMS<=1e-12，则显式退化为原BCE并记录原因。若只有部分pair差异为0，这些pair保留原权重和常数损失，不能提供非零梯度。

RMS只由训练fold计算。它缩放的是训练辅助损失的logit差，**不是线上单候选logit**。部署仍为原始 `sigmoid(eta(s,a97))`；不能把归一化pair margin当成成功概率，也不能在取得165之前使用其动作或差值。

归一化可能增强训练时的方向约束，但不保证原始q差自动变大，不保证绝对质量校准或闭环收益。

## 距离计算与数值检查

实际tau从保留Gram设计矩阵的行差直接计算，不用 `Khh+Kll−2Khl` 的近等数相减。数值截断沿用v3，不能为本轮结果额外放宽。

另计算未截断核空间的稳健距离诊断。同一状态两候选上下文相同，动作标准化差为delta_z，动作有效维度Da，上下文自身核为Kc_ss，则完整核距离平方为：

`(||delta_z||²/max(1,Da)) * (1+Kc_ss) / 3`。

与保留设计矩阵差平方比较，记录截断前/后scene等权能量与逐pair比值。近零量只作审计，不硬性断言比值数值上必须不超过1，也不按诊断结果改模型秩。

记录初始点的绝对BCE、raw pair及有效pair非截距梯度范数；同时记录训练/测试的原始logit差、q差与归一化margin，避免把损失单位变化误称作质量差扩大。

## 评估不变部分

三family仍为phase_action、prefix_action、world_action，分别保留完整112动作、可选2048前缀与27648世界池化坐标。两数据设置为paired_only84候选、augmented116候选。完整scene留一，同scene普通样本一起排除；全部标准化、核映射、RMS和损失只使用训练fold。

退出阈值0.5为主，0.25/0.75仅完整报告。付费后的候选选择仍由冻结v2独立排序器决定，每个真实分支逐状态检查与v2预测在1e-12内一致。共享质量的q165/相对排序仅诊断，不自动替换实际控制。

报告主模型为augmented/world_action/rms_pair。探索候选只在augmented/rms_pair中按world→prefix→phase固定顺序筛选，要求全部与后续plan净救回均>0、保存状态平均block<165。raw_pair、paired_only及辅助阈值不能替代。低路径97，所有获取双候选均232。

结果字典的models键为 `family/variant`；PREDICTIONS记录family、variant、model。source_hashes明确记录新analyze_v4.py和pair_quality.py，旧v3作为冻结对照。单样本CPU计时仍是预定第一fold，不等同端到端推理时间。

## 正确性检查与运行

test_pair_quality.py只用合成数据，检查两变体有限差分梯度、lambda0恢复v3、pair交换不变性、scene等权RMS、截距取消、零差退化、原logit预测、高测试候选不可影响q97、scene隔离、局部pair索引、排序器不变、距离公式和候选筛选边界。

根agent封存MANIFEST.json后运行：

```bash
.venv/bin/python audit_runs/action_quality_gate_20261116_v4/analyze_v4.py
.venv/bin/python audit_runs/action_quality_gate_20261116_v4/analyze_v4.py --supplement-root audit_runs/action_quality_gate_20261116_v2
```

每种数据设置运行六分支，共十二固定分支。输出分别为results_paired_only、results_augmented。所有结果仍是重复使用开发状态的离线筛查，不能称新rollout SR；通过后仍需要新场景闭环验证。
