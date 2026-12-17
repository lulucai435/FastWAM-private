# 候选前 8 个动作的物理采集器

本文件描述 `telemetry.py`，用于 `handover_block`、`hanging_mug` 的局部执行反馈可行性采集。实现不改任何冻结 RoboTwin 源文件，不训练模型，也不把接触或几何谓词直接变成动作质量标签。

## 接入与采样

```python
with TelemetryRecorder(task, task_name, output_dir) as recorder:
    # common prefix：只计步并保存每个 action 的执行元数据
    recorder.begin_action(plan_index, action_index, phase='prefix')
    task.take_action(action, action_type='qpos')
    recorder.end_action()
    prebranch = recorder.snapshot()
    # candidate：每个物理步均保存完整观测
    recorder.begin_action(plan_index, action_index, phase='candidate')
    task.take_action(candidate_action, action_type='qpos')
    recorder.end_action()
    recorder.finish()
```

上下文管理器临时把 `task.scene` 换为转发代理。代理的 `step()` 仅调用一次原生 `scene.step()`，随后立即采样，再返回给原生 `take_action()`。因此采样发生在物理演化之后、原生 `check_success()` 之前。没有补充 settle 物理步，没有替代动作积分器，没有主动调用 `check_success()`。其他 scene 方法及属性访问转发到原对象，退出（含异常）时恢复。

同时给左右 `mplib_planner` 加 TOPP 转发代理：返回值原样传回，异常原样重抛给原生 `take_action()`，只记录抛异常及返回零轨迹长度两种原生回退条件。回退之后仍是原生控制代码决定如何执行，采集器不替代它。

`begin_action` / `end_action` 记录请求 plan/action 索引、phase、前后 `take_action_cnt`、`eval_success`、物理步数、实际累计秒数和 TOPP 状态。成功后额外请求会被原生函数直接忽略，保存为 `native_noop`，不伪称执行了 8 个完整动作。时间原点明确为 recorder 接入、环境初始化之后；前缀步也计入累计时间。每次从实际 `scene.get_timestep()` 积分，不用固定的 `8×某个时长`。

## 保存的物理数据

- 每个机器人 articulation 的实际 `qpos/qvel`，可用时 `qacc/qf`、根位姿与根速度。每个主动关节的 drive target / velocity target 单独保存。当前任务的映射要求每个主动关节为一个自由度，运行时检查，不满足就报错。
- 左右夹爪关节从实际 articulation qpos/qvel 按 joint identity 取值；另存 mimic multiplier/offset、drive target 和原生命令缓存。三个量不混用。固定关节没有主动索引时明确 `actual_observed=false`。
- 原生 TCP 世界位姿；物体、目标以及 scene 全部刚体 actor 的位姿和可用的刚体线/角速度。静态或缺失速度不伪造为观测到的零。
- 全部原生 contacts，包括两端实体的稳定角色 key、名称、per-scene ID、每个 contact point 的位置、法线、冲量和 separation。夹爪身份按其真实 child link 实体及同侧 articulation 中的固定夹爪 link 识别，不靠左右可能重复的名称。
- `object_contact_partners/roles` 仅表示物体存在非空接触点的对端，不声明承重、稳定支撑或抓持。无接触点的 contact 仍存原始条目，但不计入该列表。冲量也只保存原值，不添加未经校准的二值阈值。
- 沿用两个任务源码的 functional point 几何差值与原生 success 谓词组成项。右夹爪“打开”明确标为 **command** 谓词；原生几何完成不等于稳定抓持、挂稳或局部质量。
- 显式 snapshot 包含 Python/NumPy RNG 状态与哈希；已经导入 Torch 时附 CPU RNG 状态与哈希，不初始化 CUDA RNG。每物理步 trace 不重复庞大的 RNG 数组。

读取 API 根据本地安装的 SAPIEN 类型存根核实：`pysapien/__init__.pyi` 的 Entity per-scene ID 与 pose，`pysapien/physx.pyi` 的 contact point impulse/normal/separation、刚体速度、articulation qpos/qvel、关节 drive target；并核对实际 RoboTwin 任务/robot 源码。该模块本身只依赖 NumPy，不导入或初始化 SAPIEN/GPU。

## 输出

- `INITIAL_STATE.json`：recorder 刚接入时的状态。共同前缀之后的 prebranch snapshot 由外层 runner 单独保存。
- `FINAL_STATE.json`：最终状态，含原生 early success 已更新的 Python 标记。
- `TRACE.jsonl.gz`：仅 candidate 阶段，每个实际物理步一条；最后物理帧的 `eval_success` 仍可能是 false，因为原生成功检查尚未执行，这符合采样位置。
- `ACTIONS.json`：前缀及候选每个请求动作的元数据，含 no-op 和异常。
- `SUMMARY.json`：计数、实际时长、实体映射，`quality_labels_created=0`。

这些是可读状态快照，并非完整 PhysX checkpoint。没有声称记录了接触求解器所有内部缓存，不能用于未经验证的中途恢复。两分支依靠共同初始场景与动作前缀重放，再由 runner 比较实际 prebranch 状态及重复分支。

## 合成验证

`test_telemetry.py` 的 11 项 CPU 测试通过，覆盖：每步恰好一次且先物理后采样、native success 之后 no-op、实际夹爪位置与命令分离、重复 link 名称下左右身份、空接触点、prefix 只计步、TOPP 异常与零长回退记录、异常时恢复代理、不消耗 RNG、变化 dt 的时间积分、raw trace 文件与原生几何定义。未用这些合成测试替代真实仿真 API 和重复性验证。
