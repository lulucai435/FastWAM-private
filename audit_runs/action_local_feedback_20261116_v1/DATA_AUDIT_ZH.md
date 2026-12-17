# 旧候选动作的局部物理反馈：数据与重放审计

日期：2026-11-16。本文件在新仿真结果产生前完成，只审计来源与采集约束。未运行 GPU，未拟合评分器，未生成局部好坏标签。

## 固定范围与来源

本轮只选择三个已经反复用于开发的关键状态，每个状态重放 low0 / high0 / low1，共 9 次短分支。low1 是重复性对照，不是新样本；不扩展场景、不训练、不宣称独立验证。

| 状态 | 原始 scene seed | 分支前执行过的预算 | 原始来源 |
|---|---:|---|---|
| handover_block，scene3，plan1 | 4300003 | 165，共1个 plan | low97_rescue_20261112_v2，episode0002/0010 |
| hanging_mug，scene8，plan6 | 4300013 | 97，共6个 plan | low97_rescue_20261112_v2，episode0000/0003 |
| hanging_mug，scene3，plan10 | 4300008 | 97，共10个 plan | rescue_signal_guards_20261112_v1，episode0007/0011 |

这些来源不是 `cluster_budget_validation_20261115_v1` 的新场景。canonical pair 在 `global_dynamic_rollout_20261026_v1/pairs/<task>/<scene>.json`，保存了最初场景 seed、instruction、setup_rng、rollout_rng、初始演员位姿与图像/命令 proprio 哈希。

[SOURCE_CASES.json](SOURCE_CASES.json) 原样保留 v1 的三个 row，并逐项复核：来源 episode/NPZ 哈希、预算、32×14 动作字节哈希、当前输入相同、共同前缀的输入/动作/预算相同。高分支有些较早 plan 没有 NPZ，但其完整动作及输入哈希仍保存在 episode；低分支拥有全部前缀 NPZ。共同前缀统一执行低来源中已验证相同的实际动作，不重新生成模型动作。

## 必须复现的初始化与动作含义

1. 用来源运行目录的 `config.json`，`demo_clean`、aloha-agilex、`eval_mode=True`、`is_test=True`、原 canonical scene id 和 scene seed。
2. 先恢复 canonical `setup_rng`，再调用原生 `setup_demo()`；沿用 canonical instruction，不重新跑专家或随机挑选指令。两个任务的 `scene_state_restoration` 都是空字典，没有额外任务属性恢复。
3. 初始场景检查需要原生 `get_obs()`、三视角 RGB 哈希、命令 proprio 哈希和所有 actor 位姿。与 canonical pair 一致后恢复 `rollout_rng`。缺少模型加载不应改变这个恢复点。
4. 原 source 设置 `skip_get_obs_within_replan=False`，所以每个高层 action 之前都取观测；重放也保留这些调用，不能只在每 8 步一次观测。`reset_model()` 只清空动作队列和计数/计时，不消费 RNG。
5. 来源动作是 normalized model output，32×14 中只执行前 8 行。动作是原生关节 qpos 与夹爪命令，不是位移增量；不得将历史动作对当前状态重新加基准。
6. 使用原 native processor 的 CPU float32 `normalizer.backward`：先按全局 z-score 建立 scale/offset，实际运算是 `(x-offset)/scale`，其中 `std_reg=1e-8`。不要改写为浮点顺序不同的 `x*std+mean`，不要沿时间步采用不同归一化。配置为 `use_stepwise_action_norm=False`、`action_state_transforms=null`。
7. 图像处理原本在 CUDA bfloat16 上做缩放与减一。既然原生模拟器已经需要 GPU，可以用不加载 WAM 权重的轻量对象调用同一预处理，以免为了 CPU/GPU 舍入差异放宽源输入检查；proprio 归一化原本就在 CPU。

可关闭 ffmpeg 文件输出，但保持原生图像生成和每步渲染/取观测。`_get_eval_video_frame()` 只拼接/pad 当前图像并写管道，不执行物理步，不调用 RNG。关闭输出应在记录中说明，不应改为无渲染环境。

## 实际运行仍需要 GPU

不加载 WAM、不调用 Transformer，不代表原生仿真可在纯 CPU 环境运行。`Base_Task.setup_scene()` 无条件创建 `SapienRenderer`，aloha-agilex config 的 planner 为 `curobo`，原生 `Robot.set_planner()` 初始化 GPU 规划器；qpos 执行使用 MPLib/TOPP，但启动路径仍有这些依赖。本轮应复用已经验证的 graphics/CUDA 环境，不为了省启动时间更换 planner 或场景物理配置。

同一任务应每个分支使用新进程，从同一初始场景重放共同前缀。不要把目前没有覆盖验证的 SAPIEN 中途快照作为相同状态的替代保证。9 次分支的动作长度分别是每个状态的 8、48、80 步共同前缀再加最多 8 步候选；无需完成后续 rollout。实际物理步数和耗时取决于 TOPP 与提前成功，不能从 8 个动作直接推出固定时间。

## 在看结果前固定的一致性检查建议

以下是严格的重放一致性工程容差，不是局部质量好坏阈值。root 应在运行协议中明确采用值后封存：

- 原始动作、预算、scene seed、instruction、配置与来源哈希：完全一致。
- 每个前缀 plan 处的原 native 输入：尽量采用完全一致检查；源 NPZ 的图像经过 bfloat16，不能仅凭这个检查断言完整物理状态一致。
- 新重放分支之间的 prestate：物体和机器人根位姿、实际 qpos、夹爪 drive targets 最大绝对差 ≤1e−7；速度/qvel ≤1e−6。四元数需对 q 与 −q 等价处理后比较，容差 1e−7。
- 分支前 action count、物理步计数、eval_success、任务 Python 离散状态、已捕获 RNG、contact 实体对和 active joint 名称：完全一致。接触点数量相同；点位置可用逐 contact 分组、确定性匹配后的 1e−6 容差，不把跨进程 pointer/id 当物理身份。
- low0/low1 的整段轨迹按物理步对齐，要求实际执行动作数和物理步数一致，再报告各物理量最大误差、接触事件分歧；候选局部差异要同时报告重复噪声。若失败，先标重复性不足，不能事后放宽容差保留“显著”结果。

旧数据没有来源时的完整中途物理状态，因此即使新分支互相一致、且初始及 plan 处观测一致，仍应表述为“来源动作的严格观测匹配重放”，不能证明未记录的源接触求解器状态逐位相同。历史最终 SR 可以说明为什么选择这些开发状态，但不得直接变成这次局部物理轨迹的标签。

## 局部反馈的解释边界

先保留原始接触、实际关节、物体/TCP 位姿、速度、目标几何量和物理时间，不立即把它们组合成好坏分数。真实左右手接触要从实体身份/关节子链接区分，不能只使用混合的 `robot.gripper_name`。drive target 不是实际 qpos；资产预定义抓取点不是实时接触点。

handover 有交接，hanging_mug 允许中间落桌、松手后重新抓取。短暂无接触或离最终目标更远均不能统一判坏。成功条件会使执行提前退出；没有额外 settle 窗口时，不能声称已验证“持续挂稳”。若某反馈没有阶段适用性或时间窗口不足，应保留 unknown，而不是补填为失败。

最小结论应回答：采集器是否忠实、局部量是否可重复、97/165 差异是否超过重复噪声、这些差异能否形成有明确物理含义的监督。即使答案为是，也还需要新数据和动态预算闭环验证，不能直接当作 SR 提升证据。
