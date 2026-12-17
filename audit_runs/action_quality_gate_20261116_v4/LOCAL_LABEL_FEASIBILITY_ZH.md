# candidate8 后的局部执行质量标签：源码可行性核查

日期：2026-11-16。仅准备下一步的数据采集设计；未改动冻结源码、未运行 GPU、未增加旧 42 对的候选特征，也未训练模型。

**可以直接测量局部抓持、支撑转移和失稳；现有保存文件不够，必须在实际执行 candidate 的前 8 个动作时补采物理状态。** 这些量不引用后续 rollout 的最终 SR；它们是候选动作的局部监督，尚不能直接等同于“值得增加预算”。

## 1. 核查的是实际运行版本

`audit_runs/cluster_budget_validation_20261115_v1/robotwin_root/envs` 实际链接到：

`audit_runs/next_wam_20261022_v1/fastwam_source/third_party/RoboTwin/envs`

下文 `envs/` 均指这个目录。运行入口是 `cluster_budget_validation_20261115_v1/runner.py:30` 的 `run_task()`，配置 `H=32, replan_steps=8`。该实验 `MANIFEST.json` 已固定如下源码哈希：

| 文件 | SHA256 |
|---|---|
| `envs/handover_block.py` | `5439712296d7e143d41f8e78b4ab86cd4fad7fb98f40f5f5abb067a462d17650` |
| `envs/hanging_mug.py` | `8793ed6be6a80b18a10690767a1910c3c49a7a9e4887ecbdd48a191ca3e03034` |
| `envs/_base_task.py` | `a4fa65537d2ba34206b89980b031e0bdc543561e01b0b1a0ae735617d577d2e7` |

两个必须保留的任务差异：

- `handover_block.play_once():49`：按初始物体 x 确定交出手；抓起、抬高、移至中间时不松手，另一手接住后才松开原手，最后放到目标块。`check_success():111` 只要求物体 functional point 0 与目标 functional point 1 的 xy 误差各小于 0.03 m、z 误差小于 0.01 m，以及右夹爪“打开”。
- `hanging_mug.play_once():41`：左手抓起后**会先在中间放下并松手**，再由右手重新抓起、挂杯。中间调用的 `place_actor()` 默认 `is_open=True`（`_base_task.py:1330`）。`check_success():81` 只要求杯 functional point 0 的 xy 距 rack 中点各小于 0.02 m、z 大于 0.86 m，以及右夹爪“打开”；没有检测持续挂稳或 rack 支撑接触。

所以，不能把“离最终目标更远”“夹爪松开”“暂时没有夹爪接触”统一标为坏动作，也不能强制策略复刻专家的每个阶段。

## 2. 建议保留的三个局部标签族

先保存可复算的连续量和事件，再冻结二值阈值；阈值仅用独立的物理/传感校准确认，不看候选预算和最终 SR。每个标签同时保存 `applicable / observed / value`，不适用或窗口不足不能填写为失败。

| 标签 | 可机械复算的量 / 事件 | 适用边界 |
|---|---|---|
| **抓持建立 / 保持** | 分左右手统计物体与夹爪指部的接触时间占比；记录实际指关节 qpos、物体高度与支撑接触、物体相对该手 TCP 的位姿变化。已抓持时，记录候选执行后接触及相对位姿是否保持；从桌面到无桌面接触且随手抬升，记录新建立抓持事件。 | 预状态已抓持时可明确评价保持；未抓持且没有建立抓持只能记“尚未发生”，不能断言本段必须抓住。接触本身不证明承重，须结合离桌与随手运动；静止时判据可能不充分。 |
| **支撑转移 / 阶段内进度** | 从接触历史构造 `左手 / 右手 / 桌面 / 目标物 / 无支撑` 状态。block 记录接收手建立并保持接触、交出手退出而物体未失稳；mug 记录稳定中间放置、右手重抓、rack 支撑等事件。在已确认持物向最终放置区移动的阶段，另存原生目标 functional point 的误差变化和当前几何目标谓词。 | 只使用分支前的物理状态及此前真实历史确定适用阶段，不用 plan 序号、专家动作索引或未来成败。相邻阶段不明确就标 unknown；直接完成目标的其他有效路径也应被接受。几何误差减小是进度诊断，不单独充当成功质量标签。 |
| **明确失稳 / 掉落** | 在先前有稳定抓持/支撑的前提下，记录支撑消失后下降位移、下降速度、姿态变化、最低高度，以及是否发生 ground 接触或掉到工作台以下。区分“短暂无接触”“非目标处落桌”“明确落地”三个事件。 | 有可靠目标支撑的释放不算掉落；mug 的中间放置也不算。短暂无支撑只记风险，不强判失败；非目标处落桌可能仍可恢复。明确落地是局部物理失败，也不直接宣称整个 rollout 不可恢复。 |

连续距离优先直接沿用原生定义：block 使用其两 functional point 的 `(abs(dx), abs(dy), abs(dz))`；mug 使用杯 functional point 相对 `(rack pose + rack functional point)/2` 的 xy 误差，以及 `z - 0.86`。额外的接触持续时间、滑移、速度阈值尚未验证，本文件不把任意数值包装成已成立的标签。

## 3. 状态来源与采样位置

- 真实接触已有入口：`_base_task.py:992 get_gripper_actor_contact_position()` 与 `:1004 check_actors_contact()` 使用 `scene.get_contacts()`、`contact.bodies[*].entity.name` 和 `contact.points`。建议保存原始接触对与接触点，并以实体/组件身份分左右手；`robot.gripper_name` 合并了两手，单靠这张合并名称表不足以判断交接。若要用冲量，还需先确认当前运行版本提供的字段；本核查未验证冲量 API。
- `robot/robot.py:182` 给出左右夹爪 joint/child link 列表；`:508`、`:517` 从 articulation 的实际 `get_qpos()` 读取手臂位置。应额外保存**夹爪实际 qpos**，而非拼在这些返回值末尾的 gripper 字段。
- **名称容易误导**：`get_left/right_arm_jointState()` 读取 drive target；`get_left/right_gripper_val()` 和 `is_*_gripper_open()` 读取命令缓存；连 `get_normal_real_gripper_val():619` 也读取 drive target。这些都不能作为实际抓紧或实际开合的真值。
- `utils/actor_utils.py:54 get_pose()`、`:72 get_functional_point()` 可提供物体/目标位姿。`:58 get_contact_point()` 是资产预定义的抓取点，**不是物理接触**。刚体速度需从 actor 的 `PhysxRigidDynamicComponent` 读取，或由带时间戳的位姿差分计算；具体速度字段需在采集器中确认。组件遍历已有 `Actor.set_mass():94` 示例。
- 采样需在 `_base_task.take_action():1501` 内每次 `scene.step()` 后、成功检查前（`:1677–1680`）完成，保存前状态、整个窗口轨迹及末状态。只在每个高层 action 结束时采样会漏掉短暂失稳/接触交换。接触持久性用实际物理时间汇总。

**8 个动作不是固定物理时长。** `take_action()` 用 TOPP 给每个动作生成不同长度的控制轨迹，失败时有 50 步回退；成功条件在每个物理步检查，一旦成立便提前退出，之后 action 直接 no-op。必须保存 `requested_actions=8`、实际执行动作数、物理步数、时间戳、TOPP 回退、early_stop 原因。成功后没有继续物理演化，不能声称已验证持续挂稳；若未来增加固定 settle 窗口，须单列为新标签协议，不能悄悄修改原候选 8 动作的估计对象。

## 4. 现有数据能做什么，缺什么

`cluster_budget_validation_20261115_v1/sr_adapter.py:147–163` 保存的每 plan NPZ 包含图像、proprio、候选动作、prompt、seed 和可选特征；没有物体速度、逐物理步接触、实际夹爪 qpos 或完整中途物理快照。`:41–61 check_scene()` 的 canonical 文件保存初始 actor pose、图像/命令 proprio 哈希和 RNG，用来对齐初始场景。`scene_state.py:2 restore_native_state()` 只为 `open_laptop` 恢复一个 Python 属性，并非模拟器中途快照恢复。

因此不能从旧 42 对的 NPZ 可靠补算这些物理标签。最小新采集应使用已保存的实际动作重放共同前缀，在同一已验证前状态分别执行来源 97/165 的前 8 个动作并记日志；不需要为了本地标签再跑到最终 SR。

分支前需要核对/保存：所有相关动态物体位姿与速度、机器人 articulation 的实际 qpos/qvel、夹爪命令及 drive targets、支撑/接触状态、实际时间与 action 计数、`eval_success` 等 Python 状态、RNG 及控制器/规划器相关状态。若采用快照恢复，必须先验证该 SAPIEN 版本的序列化覆盖面及恢复后同动作结果，尤其是接触求解器状态；这里尚未发现本项目可直接复用的完整快照实现。优先考虑共同初始场景重放同一动作前缀，并校验上述中途物理量，而不是只比较图像和命令 proprio。

## 5. 用途与限制

这些标签可让共享 `q(s,a)` 学习“这个候选实际执行后是否抓稳、推进或失稳”，避免把同一 rollout 的最终成败复制给每个早期 plan。训练标签允许使用执行后的模拟器真值；线上获取决策仍只能看 97 候选及其可获得表征，不能读取未来接触、165 候选或标签。

建议下一次仅做少量新场景的采集器可行性检查：看两预算候选能否产生可重复、阶段适用的局部质量差异，并报告 unknown 比例。若两候选在这 8 个动作内局部量仍几乎相同，就说明此窗口/标签不足以区分，而不是立即再拟合分类器。局部抓稳不保证最终 SR，任务特定几何也不自动支持跨任务泛化；最终仍需独立新场景的逐 inference 动态预算 rollout 验证。
