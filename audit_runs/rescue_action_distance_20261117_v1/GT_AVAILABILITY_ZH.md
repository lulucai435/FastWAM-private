# 救回动作的 GT / 完整计算参考可用性

日期：2026-11-17。只读核查；没有运行专家、加载 WAM 或重新推理。逐状态与来源哈希见 [GT_SOURCE_INDEX.json](GT_SOURCE_INDEX.json)。

**7个同状态救回配对都保留了实际97/165动作，因而两者可以直接计算差异。在已核查的数据中，尚未找到这7个当前状态可直接使用的专家GT数组或Full300数组。** 必须区分专家示范与完整计算模型输出：后者只衡量模型保真度，不是专家真值，也不保证任务一定成功。

## 逐状态可用性

|任务|scene|原始plan编号|场景seed|实际97/165|可核对的同状态专家GT|现存同状态Full300数组|
|---|---:|---:|---:|---|---|---|
|click_alarmclock|0|0|4300000|有|未找到|未找到|
|click_alarmclock|4|0|4300005|有|未找到|未找到|
|place_burger_fries|4|0|4300004|有|未找到|未找到|
|put_bottles_dustbin|4|0|4300005|有|未找到|未找到|
|stack_blocks_three|9|0|4300009|有|未找到|未找到|
|handover_block|3|1|4300003|有，共同前缀165|未找到|未找到|
|hanging_mug|8|6|4300013|有，共同前缀6次97|未找到|未找到|

## 为什么现有专家数据不能直接套用

1. 当前来源NPZ只含 `input_image, proprio, action, prompt, seed`；其中seed为推理噪声seed42，不能与场景seed混淆。没有专家动作字段。
2. 原始canonical pair保存场景seed、物体位姿、输入哈希、初始化/rollout RNG及任务描述信息，没有专家动作序列。源搜索有既存pair时直接复用已接受场景，不再执行 `play_once()`。
3. 原始专家可行性检查即使曾运行 `play_once()`，`Base_Task` 的实际保存开关是 `save_data`，默认False；`demo_clean.yml` 的 `collect_data: true` 不能据此当成已经保存专家动作。相关评测入口未启用 `save_data`，相应robotwin_root/data目录也不存在。
4. 本地LeRobot训练集确实有 `action`。但其episodes元数据只有 `episode_index/tasks/length`，info中没有场景seed或canonical物体状态映射；不能用同一个episode编号、同任务名称或类似语言指令，把训练示范当作当前评测场景的GT。
5. 对5个p0状态，可考虑从核对后的相同初始场景重新运行专家并明确动作采样对齐；对p1/p6状态，策略已经走过不同前缀，相同初始场景专家的相同序号动作通常不对应当前状态。应从重建的当前状态调用适用专家，或明确另一个可解释的对齐规则，不能直接逐索引减去专家轨迹。

原生专家控制与策略候选的采样/执行时间也要区分。当前策略输出的是32个归一化目标关节命令，执行前8个；每个命令经过TOPP，物理耗时不固定。若补采专家，需先固定与模型动作序列匹配的采样方式，再报告逐动作误差；不能把相同物理时间与相同动作索引混用。

## 为什么旧 Full300 结果暂时不能直接算

- `global_dynamic_rollout_20261026_v1/runs/<task>/full_cg/episodes/<scene>.json` 覆盖这些相同canonical场景，实际每次为300个action block。但plan记录只保存动作SHA、预算和耗时，没有动作数组；对应目录也没有保存输入/输出NPZ。哈希不能恢复动作数值。
- 5个首plan的历史Full动作哈希均不等于当前97或165来源动作哈希，不能把已有某个来源动作当作丢失的Full数组。两个后续plan还存在完整Full rollout已经走到不同状态的问题，索引相同不代表输入相同。
- `rescue_signal_search_20261113_v1/features/<state>/DIAGNOSTIC.npz` 已逐个检查，只有 `action97/action165/recorded_action97`；这里称“full actions”意指完成整个去噪的候选，不是300预算。
- 旧 `state_budget_curves_20261028_v1` / `control_value_budget_20261029_v1` 确实保存Full参考，但它们来自训练数据集抽取状态，例如episode20/frame0，推理噪声seed为20281021。它们不是当前场景seed430xxxx、噪声seed42的救回状态，不能直接拼接比较。
- 对当前7个输入payload SHA进行相关audit_runs JSON检索，匹配项落在救回及其后续97/165信号探针链，没有发现可绑定的Full300输出缓存。此结论限于已核查的本地记录，不排除未纳入索引的外部文件。

## 可以直接开展的对比

当前可立即报告实际执行来源97/165的前8步与完整32步差异；无需重新推理。若GT指无ACS的完整模型，可以在现有7个输入上补采Full300：固定图像、proprio、prompt、seed42、H32、N10、sigma5和模型版本，并核对实际计算量及数值后端。若完整模型使用eager而来源97/165使用编译后端，应额外量化后端漂移，避免把后端差异全部解释成预算差异。

补采后的Full误差须命名为“相对完整模型的动作差异”，而非专家GT误差。当前文件没有据此启动任何新推理或专家采集。
