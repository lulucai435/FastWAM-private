# FastWAM Head-aware 实验小结

**当前结论：FUNCTIONAL SPECIALIZATION: PARTIAL。** Action-DiT 中确有稳定的 video/action 偏好，RoboTwin 冻结状态干预也显示相应的因果差异；但 action 偏好 head 的非偏好边仍会影响预测，且尚无 RoboTwin 闭环成功率（SR）结果。以下 head 编号均从 0 开始。

| 实验 | 范围与做法 | 主要结果 |
|---|---|---|
| [LIBERO head 功能审计](../audit_runs/action_video_heads_20260926_v1/REPORT.md) | 12 任务、36 episode、108 个冻结状态；观察 attention，并对代表性 head 删除 video 或单相机 KV | 可见 video/action 与相机偏好；部分相机消融方向在 12/12 任务一致。但多数单 head 的动作误差小于 eager 与 compiled 路径本身的数值差异，因此只得出 **PARTIAL**。 |
| [LIBERO head 交互审计](../audit_runs/action_head_interaction_20260927_v2/results_v2/REPORT.md) | 同一批 108 状态，记录全部 30×24 个 head 的 query–key 矩阵、video/action 输出分量，并做固定观测换噪声探针 | attention mass 与投影后的信息贡献不等价；部分 head 的 action 局部连接模式稳定，但状态变化是主要波动来源。该实验是观察性的，不证明最终动作因果性。 |
| [LIBERO head-aware 近似评估](../audit_runs/head_aware_acceleration_20260928_v3/results_v3/REPORT.md) | 对固定 head 分配做稠密 mask 模拟，与同层随机分配和等连接数对照比较；确认集 72 状态 | 最大删边设置只移除目标 mixed-attention 连接的 **6.75%**；head-aware 的前 10 个执行动作 RMSE 中位数 **0.00188**，低于三个随机对照（**0.00593–0.03967**）。这是冻结动作保真度结果；没有稀疏 kernel、生产加速或 SR 证据。 |
| RoboTwin [profiling](../audit_runs/head_aware_robotwin_20260929_v1/profile_analysis_v1/ANALYSIS_COMPLETE.json) 与 [因果干预](../audit_runs/head_aware_robotwin_20260929_v1/causal_analysis_v1/causal_analysis.json) | 12 任务×3 episode×早/中/晚状态＝**108 状态**；完整 N=10、30 层×24 head；选 5 video、5 action、5 mixed head。分别删除单 head 的 video 或 action KV 边，比较固定步 velocity 与完整 10 步 14D 动作，并用同层随机 head 和 sham 对照 | 10 个强偏好 head 的完整动作误差均为删**偏好边 > 非偏好边**，任务 bootstrap 的 log 因果特异性区间均高于 0；sham 最大 RMSE **0**。video head 删非偏好 action 边的平均 RMSE 为 **0–0.00058**，action head 删非偏好 video 边仍有 **约 0.0024–0.0025**。10 个强偏好 head 的非偏好边干预平均误差都低于对应同层随机对照。 |

RoboTwin 的 [偏好与因果对照表](../audit_runs/head_aware_robotwin_20260929_v1/causal_analysis_v1/causal_specificity_summary.csv) 中，5 个 video head 的偏好/非偏好效应比约 **6.4–3111**，5 个 action head 为 **1.14–3.20**；接近零的分母和 `1e-6` 平滑会放大前一组比值，因此更应看绝对误差。仅在这 10 个已筛选 head 上，偏好强度与因果特异性的 Spearman ρ 为 **0.855**，不能当作 720 个 head 的无偏全局相关性。

**尚未完成：** RoboTwin 闭环的 Full、非偏好边删除、偏好边删除、等数量同层随机删除四组配对 SR。当前只有 [L3 试跑脚本](../audit_runs/head_aware_robotwin_20260929_v1/l3_source_v1/worker_l3_pilot.sh)，没有闭环结果文件。因此目前可以说“冻结状态下存在局部功能特化”，还不能说删边保持 RoboTwin SR，更不能声称推理加速。
