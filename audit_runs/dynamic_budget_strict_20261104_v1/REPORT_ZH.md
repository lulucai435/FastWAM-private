# 严格累计预算：已曝光状态的机制复验

本轮使用上轮冻结 FIT 与已采集的144个 development、24个已曝光 test 状态。不训练预测器、不改候选代表/阈值/lambda、不运行GPU或闭环，不把旧测试重新称为盲测。

每个顺序独立从零信用开始，全局账本不按任务或episode重置；每完成t次请求，实际action层调用累计不超过目标预算×t。每个候选成本已包含33次公共前缀调用。未用完的额度可延后使用，不允许初始透支。

ridge保留原 gain−lambda×calls，在当前可承担候选中选择最大效用；运动门控仅在必要时降档。所有决策完成后才读取动作误差数组。

## 严格预算与动作误差

原顺序为主诊断，固定seed交错是事先指定的顺序敏感性检查，两者均完整报告，不根据结果择优。

| 顺序 | 方法 | 目标 | 实际均值调用 | 欠用 | 强制降档 | 前8平均RMSE | 全局可行随机差 | 任务内可行随机差 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| source_order | input_only@138 | 138 | 134.417 | 3.583 | 3/24 | 0.0037941 | -0.0000896 | -0.0000220 |
| source_order | prefix_control@138 | 138 | 136.125 | 1.875 | 7/24 | 0.0037699 | -0.0000788 | -0.0000004 |
| source_order | plus_world@138 | 138 | 135.542 | 2.458 | 3/24 | 0.0038067 | -0.0000635 | -0.0000292 |
| source_order | motion_gate@138 | 138 | 137.417 | 0.583 | 0/24 | 0.0037266 | -0.0000223 | -0.0000200 |
| source_order | frozen_static@138 | 138 | 138.000 | 0.000 | 0/24 | 0.0037303 | -0.0000000 | -0.0000000 |
| source_order | frozen_state_blind@138 | 138 | 138.000 | 0.000 | 0/24 | 0.0037303 | -0.0000000 | -0.0000000 |
| source_order | input_only@150 | 150 | 146.375 | 3.625 | 3/24 | 0.0036709 | +0.0000410 | +0.0000273 |
| source_order | prefix_control@150 | 150 | 146.917 | 3.083 | 2/24 | 0.0035781 | -0.0000547 | -0.0000518 |
| source_order | plus_world@150 | 150 | 146.333 | 3.667 | 6/24 | 0.0034726 | -0.0001781 | -0.0001557 |
| source_order | motion_gate@150 | 150 | 145.292 | 4.708 | 1/24 | 0.0036113 | -0.0000125 | -0.0000466 |
| source_order | frozen_static@150 | 150 | 138.000 | 12.000 | 0/24 | 0.0037303 | -0.0000000 | -0.0000000 |
| source_order | frozen_state_blind@150 | 150 | 145.875 | 4.125 | 0/24 | 0.0036826 | +0.0000788 | +0.0000566 |
| seeded_task_interleaved | input_only@138 | 138 | 137.250 | 0.750 | 1/24 | 0.0037428 | -0.0000808 | -0.0000062 |
| seeded_task_interleaved | prefix_control@138 | 138 | 137.292 | 0.708 | 7/24 | 0.0037791 | -0.0000216 | +0.0000387 |
| seeded_task_interleaved | plus_world@138 | 138 | 134.417 | 3.583 | 4/24 | 0.0038063 | -0.0000730 | -0.0000339 |
| seeded_task_interleaved | motion_gate@138 | 138 | 137.417 | 0.583 | 0/24 | 0.0037266 | -0.0000223 | -0.0000192 |
| seeded_task_interleaved | frozen_static@138 | 138 | 138.000 | 0.000 | 0/24 | 0.0037303 | +0.0000000 | +0.0000000 |
| seeded_task_interleaved | frozen_state_blind@138 | 138 | 138.000 | 0.000 | 0/24 | 0.0037303 | +0.0000000 | +0.0000000 |
| seeded_task_interleaved | input_only@150 | 150 | 148.625 | 1.375 | 1/24 | 0.0036516 | +0.0000639 | +0.0000242 |
| seeded_task_interleaved | prefix_control@150 | 150 | 147.500 | 2.500 | 2/24 | 0.0036013 | -0.0000091 | -0.0000045 |
| seeded_task_interleaved | plus_world@150 | 150 | 148.042 | 1.958 | 5/24 | 0.0036217 | +0.0000080 | -0.0000426 |
| seeded_task_interleaved | motion_gate@150 | 150 | 145.292 | 4.708 | 1/24 | 0.0036300 | -0.0000006 | -0.0000482 |
| seeded_task_interleaved | frozen_static@150 | 150 | 138.000 | 12.000 | 0/24 | 0.0037303 | +0.0000000 | +0.0000000 |
| seeded_task_interleaved | frozen_state_blind@150 | 150 | 145.875 | 4.125 | 0/24 | 0.0037109 | +0.0000973 | +0.0001526 |

所有已报告策略均逐前缀验证预算。表中随机差为策略RMSE减随机期望，负值表示更低。相同目标不保证相同实际花费；与前缀/运动/静态/无状态混合的实际成本差保存在RESULTS.json。

## 同直方图随机的拒绝采样

每个控制最多尝试50000次，目标接受1000次。随机排列保持完整候选直方图与实际总成本，任务内版本还保持各任务直方图；只接受每个前缀均可承担的排列。

这些是事后离线对照：它们知道整条序列的候选直方图，不能因预算可行就称为在线因果策略。分配区间仅描述固定序列上的随机分配变化，不是任务泛化置信区间。

| 策略 | 对照 | 接受/尝试 | 是否达到目标 | 不同接受排列数 | 随机分配均值95%区间 |
|---|---|---:|---|---:|---|
| source_order/input_only@138 | global | 1000/1571 | True | 1000 | [0.0037647, 0.0039928] |
| source_order/input_only@138 | within_task | 1000/1470 | True | 965 | [0.0037408, 0.0038925] |
| source_order/prefix_control@138 | global | 1000/2425 | True | 1000 | [0.0037127, 0.0039599] |
| source_order/prefix_control@138 | within_task | 1000/3015 | True | 894 | [0.0037005, 0.0038360] |
| source_order/plus_world@138 | global | 1000/2316 | True | 1000 | [0.0037174, 0.0039883] |
| source_order/plus_world@138 | within_task | 1000/2297 | True | 982 | [0.0037603, 0.0039102] |
| source_order/motion_gate@138 | global | 1000/1000 | True | 24 | [0.0037180, 0.0038059] |
| source_order/motion_gate@138 | within_task | 1000/1000 | True | 4 | [0.0037266, 0.0037676] |
| source_order/frozen_static@138 | global | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| source_order/frozen_static@138 | within_task | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| source_order/frozen_state_blind@138 | global | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| source_order/frozen_state_blind@138 | within_task | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| source_order/input_only@150 | global | 1000/3353 | True | 1000 | [0.0034690, 0.0037762] |
| source_order/input_only@150 | within_task | 1000/3899 | True | 875 | [0.0035807, 0.0037154] |
| source_order/prefix_control@150 | global | 1000/4160 | True | 1000 | [0.0034693, 0.0037792] |
| source_order/prefix_control@150 | within_task | 1000/8318 | True | 673 | [0.0035723, 0.0036989] |
| source_order/plus_world@150 | global | 1000/3684 | True | 1000 | [0.0034949, 0.0038055] |
| source_order/plus_world@150 | within_task | 1000/4104 | True | 980 | [0.0034968, 0.0037683] |
| source_order/motion_gate@150 | global | 1000/2352 | True | 1000 | [0.0034798, 0.0037601] |
| source_order/motion_gate@150 | within_task | 1000/1988 | True | 882 | [0.0035344, 0.0037861] |
| source_order/frozen_static@150 | global | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| source_order/frozen_static@150 | within_task | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| source_order/frozen_state_blind@150 | global | 1000/2461 | True | 997 | [0.0034707, 0.0037273] |
| source_order/frozen_state_blind@150 | within_task | 1000/2009 | True | 680 | [0.0035068, 0.0037493] |
| seeded_task_interleaved/input_only@138 | global | 1000/5043 | True | 1000 | [0.0036764, 0.0039573] |
| seeded_task_interleaved/input_only@138 | within_task | 1000/4690 | True | 733 | [0.0036809, 0.0038188] |
| seeded_task_interleaved/prefix_control@138 | global | 1000/4016 | True | 1000 | [0.0036622, 0.0039208] |
| seeded_task_interleaved/prefix_control@138 | within_task | 1000/3124 | True | 175 | [0.0036957, 0.0037913] |
| seeded_task_interleaved/plus_world@138 | global | 1000/1567 | True | 1000 | [0.0037322, 0.0040035] |
| seeded_task_interleaved/plus_world@138 | within_task | 1000/1412 | True | 973 | [0.0037643, 0.0039155] |
| seeded_task_interleaved/motion_gate@138 | global | 1000/1000 | True | 24 | [0.0037180, 0.0038059] |
| seeded_task_interleaved/motion_gate@138 | within_task | 1000/1000 | True | 4 | [0.0037266, 0.0037676] |
| seeded_task_interleaved/frozen_static@138 | global | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| seeded_task_interleaved/frozen_static@138 | within_task | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| seeded_task_interleaved/frozen_state_blind@138 | global | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| seeded_task_interleaved/frozen_state_blind@138 | within_task | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| seeded_task_interleaved/input_only@150 | global | 1000/7486 | True | 1000 | [0.0034389, 0.0037441] |
| seeded_task_interleaved/input_only@150 | within_task | 1000/27062 | True | 41 | [0.0035723, 0.0037036] |
| seeded_task_interleaved/prefix_control@150 | global | 1000/4700 | True | 1000 | [0.0034547, 0.0037599] |
| seeded_task_interleaved/prefix_control@150 | within_task | 1000/5843 | True | 741 | [0.0035383, 0.0036793] |
| seeded_task_interleaved/plus_world@150 | global | 1000/6097 | True | 1000 | [0.0034461, 0.0037688] |
| seeded_task_interleaved/plus_world@150 | within_task | 1000/5912 | True | 943 | [0.0035445, 0.0037822] |
| seeded_task_interleaved/motion_gate@150 | global | 1000/2334 | True | 1000 | [0.0034755, 0.0037740] |
| seeded_task_interleaved/motion_gate@150 | within_task | 1000/2976 | True | 847 | [0.0035482, 0.0038049] |
| seeded_task_interleaved/frozen_static@150 | global | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| seeded_task_interleaved/frozen_static@150 | within_task | 1000/1000 | True | 1 | [0.0037303, 0.0037303] |
| seeded_task_interleaved/frozen_state_blind@150 | global | 1000/2359 | True | 996 | [0.0034704, 0.0037406] |
| seeded_task_interleaved/frozen_state_blind@150 | within_task | 1000/1678 | True | 712 | [0.0034291, 0.0037012] |

## oracle空间

| 顺序/目标 | 每前缀可行oracle RMSE | 仅总预算oracle RMSE | 前缀oracle实际均值调用 |
|---|---:|---:|---:|
| source_order@138 | 0.0035084 | 0.0034479 | 137.792 |
| source_order@150 | 0.0032985 | 0.0032884 | 149.750 |
| seeded_task_interleaved@138 | 0.0034647 | 0.0034479 | 137.750 |
| seeded_task_interleaved@150 | 0.0032954 | 0.0032884 | 149.750 |

两个oracle都使用全体误差标签，是不可部署的事后DP。每前缀oracle也不是在线算法，只给此序列、候选库和预算约束下的误差下界。

## 解释范围

严格预算只约束层调用次数，未测量GPU实际时延、特征提取开销或SR。这是预存独立状态动作上的策略重放；没有新执行整条闭环轨迹。两个顺序的账本是诊断假设，不构成实际机器人请求分布。

24状态仅来自6个已曝光任务。任务ID只用于预先确定交错顺序和随机分组，不输入选择器。不得根据本轮结果调整模型、seed或规则再继续把这些状态当作确认性测试。

完整development诊断、所有前缀账本、原始不受约束提议及强制降档记录见RESULTS.json和per_decision.csv。
