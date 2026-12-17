# 候选动作质量数据审计

本文件由 build_dataset.py 生成；仅检查已有记录，没有新GPU推理或模拟器分叉。

纳入 42 个同状态候选对、10 个场景组、6 个任务。每对有97/165两个完整候选动作，共84个有后续结果的候选。

|结局|状态对数|
|---|---:|
|rescue|7|
|harm|7|
|both_succeed|3|
|both_fail|25|

有历史状态32个，结局：{"both_fail": 22, "rescue": 2, "both_succeed": 2, "harm": 6}。
另有24个多plan干预窗口，全部排除出本轮单候选质量监督。

监督含义：执行当前候选的前8个动作，之后使用固定97策略直至成功或相同剩余环境步数上限；两候选当前为97/165。独立检查了两边实际后续预算全部为97，并检查名义计划没有在成功提前结束之后隐藏未来升级。

同起点证据：canonical pair及seed一致；两轨迹在干预前的全部输入hash、动作hash、预算和mask一致；当前NPZ的图像、本体状态、prompt和seed逐元素一致；配置、模型路径、动作范围与总步数限制一致。当前NPZ与episode中的动作数组、action hash完全一致。源episode、输入、规则、runtime及warmup文件均固定hash。

证据边界：旧实验通过相同场景和动作前缀重放到分叉点，没有保存完整SAPIEN内部状态快照，因此不能宣称逐隐藏物理变量的快照恢复已被验证。

共有9个状态的共同前缀含一次165：handover_block/3 的p1正例，以及hanging_mug/9的8个窗口第二plan（均都失败）。例如handover两边共同的p0使用165；这些是合法的条件状态，后续全部97，但并非纯97轨迹的相应plan。CASES中prefix_has_high和prefix_budget_sequence明确标记；不得与原纯97轨迹同索引观测混合。

候选action是model.infer_action的归一化输出（float32存储、32×14），不是机器人物理坐标。deploy_policy随后反归一化并执行前8动作；不能把它与proprio直接相减当物理误差。

这些是已看过结果的开发数据，存在按历史差异选场景与首次救回后停止搜索的选择偏差。模型评估必须按scene分组，成对候选不可分开，不能称为新场景独立SR验证。每候选仅一次观测结局，不能直接当作准确成功概率。

CASES.json保留原始low_success/high_success、current兼容描述、候选来源、动作、前缀摘要与所有来源hash。
