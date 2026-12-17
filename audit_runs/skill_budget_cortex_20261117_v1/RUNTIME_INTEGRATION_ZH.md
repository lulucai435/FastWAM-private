# 技能阶段预算：最小运行时接入方案

本次只读定位，未修改旧实验、未启动 GPU 或新 rollout。结论：现有运行时已经能在每次 plan 之前直接选择固定 97 或 165 的完整 ACS 图；一个基于当前模拟器状态的阶段规则无需先计算 97 候选，也无需走 232 次追加计算路径。

## 可直接复用的入口

| 位置 | 已有行为 | 新实验所需变化 |
|---|---|---|
| `audit_runs/low97_rescue_20261112_v2/budget_router.py:44`，`Router.__call__` | 调用 `budget_for(case, plan_index)`，然后只执行 `self.loops[b](*args)` 一次 | 在新副本中消费阶段选择器产生的 `chosen_budget`，记录选择理由与对应 plan index |
| 同文件 `Router.__init__`、`warm`、`reset` | 持有 97/165 两张编译图；暖机检查实际 block 数、重复输出与切图隔离；每场景重置计数 | 保留图和检查，阶段状态也随场景重置；暖机不能消耗控制器触发次数或历史 |
| `audit_runs/low97_rescue_20261112_v2/sr_adapter.py:87`，`install(policy)` 内 `call` | 对 `model.infer_action` 包装；拿到当前拼接图、归一化 proprio、prompt；计时并保存 action/input/hash | 新副本加入阶段观测、决策日志、决策耗时；所有组保存每次 plan 的输入，而非仅干预附近 |
| `audit_runs/low97_rescue_20261112_v2/robotwin_root/policy/fastwam_policy/deploy_policy.py:294`，`WorldActionRobotWinPolicy.step(task_env, observation)` | 仅当 action queue 为空才生成下个 chunk；此处同时持有原始当前观测和模拟器 env | 最方便的预决策钩子：队列为空时读取一次当前状态并选预算，然后调用原 step |
| 同文件 `:245`，`_infer_action_chunk` | 当前 RGB→模型拼图，当前 joint vector→归一化 proprio，调用 infer，再反归一化动作 | 无需修改模型或训练；阶段规则可在此之前完成 |
| 同文件 `:279`，`get_previous_action_tail` | 能获取上次计划尚未执行的归一化动作尾部 | 属于因果历史，但最初阶段规则可以不使用；不能误当当前候选动作 |
| `audit_runs/low97_rescue_20261112_v2/sr_adapter.py:37`，`check_scene` | 验证初始图像/状态/actor，恢复 rollout RNG，重置 router | 新实验仍保持相同初始状态与随机数；记录阶段观察器、控制器的初始状态 |

`runtime.adapt_infer` 实际从 `audit_runs/action_residual_acs_20261019_v1/legacy_runtime.py:38` 导入。它只替换模型内部十次动作去噪循环，上游视频编码、prompt 编码和 scheduler 构建沿用原位置。完整图路由不依赖候选动作；每个计分 plan 的动作 fresh-block 数就是 97 或 165，`shadow_extra_layer_calls=0`。视频计算、状态读取和决策仍需计入整体耗时。

已有另一条因果预算实现是 `audit_runs/cluster_budget_validation_20261115_v1/runtime_router.py`：共同先算第一次 30 blocks，再按信号续算。它使用 eager 后端。当前阶段试验可以更简单地复用上表的完整编译图路径，避免无必要切换后端；不能把 eager 与编译图的历史 SR 当作同一策略输出。

## 当前可获得的状态

原始 `observation` 在 `encode_obs` 中原样返回。新 step 钩子可直接读取三相机 RGB 和 `observation['joint_action']['vector']`；当前模型输入还可在 `sr_adapter.call` 取得。历史由新控制器保存此前的阶段观测/动作统计，每次 reset 清空，不读后续记录。

privileged 阶段试验可以只读以下模拟器状态：

- 物体与目标：`env.box` / `env.target_box`（交接积木），`env.mug` / `env.rack`（挂杯）的 `get_pose()`，必要时对应 functional point。
- TCP：`env.robot.get_left_tcp_pose()`、`get_right_tcp_pose()`，是世界坐标位置和姿态。
- 实际关节：`left_entity/right_entity.get_qpos()`、`get_qvel()`；夹爪实际关节通过 gripper joint 到 active joint 的索引映射读取。
- 夹爪命令：`get_left_gripper_val()`、`get_right_gripper_val()`。命令与实际关节分开保存，不能把闭合命令直接标成已抓住。
- 当前接触：`env.scene.get_contacts()` 及物体/左右夹爪/桌面实体映射。接触本身不等于稳定抓持或承重。

已有读取代码在 `audit_runs/action_local_feedback_20261116_v1/telemetry.py`：`TelemetryRecorder`（128）、`_register_entities`（164）、`_robot_state`（206）、`_contacts`（236）、`snapshot`（274）。它目前只支持上述两个任务。阶段规则可参考这些读法实现一个精简 reader；不要为一次预算决策复制整条物理 trace 或安装 `scene.step` 代理。读取不能调用额外 `env.get_obs()`、`scene.step()`、专家 `play_once()` 或任何会改变场景的操作。

建议明确写入允许输入的字段：物体/TCP相对位置、实际夹爪位置、当前接触角色、此前同类状态及其变化。不要把 `snapshot` 中的 `eval_success`、`plan_success`、未来轨迹或后验救回标签传给选择器。阶段是这些状态的规则判断，并非执行 expert 函数得到的隐藏程序计数器。

## 最小新增实现

1. 新实验目录中创建 `stage_observer.py` 和 `stage_controller.py`：前者只读当前状态，后者提供 `reset()`、`decide(current, history, plan_index)`。输出 budget、phase、rule、confidence/unknown、触发次数。阈值及首次 plan 处理写入新协议。
2. 新 `sr_adapter.install` 包装已有绑定的 `policy.step`。仅在 `not policy.pending_actions` 时读取状态、选择预算，把决策和预期 plan index 交给 router；调用原 step。普通执行 chunk 内的第 2～8 步不重新选预算。保留原有 observation 获取和 take_action 时序。
3. 新 router 消费每次 pending decision 并断言 index 一致、budget∈{97,165}，只执行对应完整图。暖机走原 warm 分支，不消费 pending decision，也不更新阶段历史。生成动作后再确认一次决策已消费。
4. 每次 plan 记录 `stage_observation`、`decision`、`selector_ms`、`inference_ms`、两者合计、实际 layer calls、输入/动作 hash。将模拟器状态读取成本计入 selector；磁盘序列化另记，所有组一致。当前实测 `wall_ms` 从 infer 开始，不会自动包含 step 预钩子的耗时，需要显式相加。
5. 新 runner/common/协议使用自己的输出、case、schedule/hash 和 resume 逻辑。复用的图与 mask 固定，不写回旧封存目录。旧 worker 的 `resume_static_after.py` 是旧任务遗留行为，不应复制到新启动脚本。

旧 `deploy_policy.py` 属于封存实验，应保持不变；已核实 `robotwin_root/policy`、`envs` 都是共享链接，policy 文件最终指向 `audit_runs/next_wam_20261022_v1/fastwam_source/experiments/robotwin/fastwam_policy/deploy_policy.py`。可以在新目录建立 policy/eval 入口副本，或通过新 `install` 对 policy 实例包装；检查 Python 导入顺序让 `sr_adapter/common/runtime_router` 实际来自新目录。旧 eval 脚本直接导入 common/sr_adapter 的多个函数，新副本必须提供对应接口，不能仅换 router 然后仍引用旧 CASES/MANIFEST。

本地环境可参考 `audit_runs/action_local_feedback_20261116_v1/runtime_env.sh` 的主机 libcuda 优先和 8 个 cuDNN 9.7.1 库预加载。该脚本会设置自己的输出/cache 路径并 exec Python，不能原样作为新 worker 的 source；在新 wrapper 中按实际新路径配置。

## 一个可跑的小试验形态

先限定交接积木与挂杯两个任务。所有组固定相同首 plan 预算，从第 2 次 plan 开始：基线继续 97；两种干预分别在预先定义的“远离交互的移动”和“接近交互/接触转换”条件首次满足时，仅升级一次至 165，之后恢复 97。条件没有出现时记录未触发，不事后补选 plan。单次升级的额外动作计算固定为 68 blocks，可比较同计算量下的结果。

这只是 privileged 阶段规则的因果试验，不是已完成的 WAM 信号选择器。若规则有效，再用当前 RGB/WAM 内部表征预测同一阶段/状态；如果需要当前视频编码后的表征，其读取必须位于视频 prefill 之后、动作完整图路由之前，并把额外开销纳入测量。
