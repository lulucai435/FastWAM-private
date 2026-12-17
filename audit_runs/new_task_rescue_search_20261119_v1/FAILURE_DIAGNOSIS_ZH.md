# 两条失败源轨迹与有限局部升预算窗口

本记录只分析已完成 pilot 的两条 fixed97 失败开发轨迹，用于在新审计根目录预定有限的 165 局部替换窗口。它不是在线状态信号有效性的证明，也不是独立泛化测试。两条对应 fixed165 也失败，不能据此推断 97/165 混合轨迹无效；混合后的动作与后续状态必须实际重放才能判断。

源目录为 `/data/code/FastWAM/audit_runs/cross_task_budget_pilot_20261119_v1`，以下源相对路径均相对于该目录。此次 CPU 诊断没有启动模拟器或 GPU，没有修改源文件。可复算数据与来源 SHA-256 保存在 [FAILURE_DIAGNOSIS.json](FAILURE_DIAGNOSIS.json)，复算脚本为 [recompute_failure_diagnosis.py](recompute_failure_diagnosis.py)。

| 任务 | 源场景 | seed | fixed97 case | fixed165 case | 两个源结果 |
| --- | --- | --- | --- | --- | --- |
| turn_switch | scene 0 | 2026210000 | 0000 | 0001 | 均失败，50 plans / 400 steps |
| press_stapler | scene 1 | 2026230100 | 0002 | 0003 | 均失败，50 plans / 400 steps |

对应轨迹位于 `runs/<task>/search/episodes/<case>.json` 和同名 `.plans.jsonl`；场景与资产身份分别取自 `pairs/turn_switch/0000.json`、`pairs/press_stapler/0001.json`。前者为 `056_switch/base0`、right arm；后者为 `048_stapler/base1`、left arm。

## 时间与接触口径

本文 plan 编号从 1 开始，等于日志 `plan_index + 1`。`stage_observation` 在该 plan 生成动作前记录；例如 plan 6 看到的状态来自 plan 5 执行动作之后。源轨迹每次执行 8 steps 再重规划。接触发生的精确环境步不由这些重规划采样确定，因此本文只说“首次记录到”，不把采样时刻当作连续物理过程中的精确首次发生时刻。

`scene.get_contacts()` 可含正 separation、零 impulse 的接近候选。`contact_roles` 中出现 gripper 不等于实际受力、稳定抓取或正确作用位置。复算另以单触点冲量范数 `> 1e-6` 标记已观测非零冲量；此阈值只是诊断约定，不参与 native 成功判定。所有候选点都保留，不以冲量筛掉 native 判据原本会检查的点。

| 源轨迹 | 首次记录 gripper 接触候选 | 首次记录非零冲量 |
| --- | --- | --- |
| turn_switch fixed97 | plan 6 | plan 7 |
| turn_switch fixed165 | plan 7 | plan 7 |
| press_stapler fixed97 | plan 10 | plan 12 |
| press_stapler fixed165 | plan 10 | plan 12 |

## turn_switch：到达对象附近，但关节未沿成功方向推进

fixed97 plan 5 尚无候选接触，右 TCP 为 `(0.2471, -0.0882, 0.9908)` m。plan 6 TCP 到 `(0.1794, -0.0093, 0.8964)` m，唯一候选为 `fr_link7–link_1`，各点 separation 约 `+19.48…+19.54` mm，impulse 全零。plan 7 才记录到 `link_0` 的非零冲量；TCP 降至 `(0.1622, 0.0010, 0.8552)` m，qpos 已接近 0。

之后 qpos 持续贴近下限，而右 TCP 缓慢偏移并趋于停滞：plan 12 为 `(0.1550, 0.0091, 0.8605)` m，plan 20 为 `(0.1501, 0.0087, 0.8637)` m，plan 50 为 `(0.1410, 0.0078, 0.8632)` m。plan 50 qpos 为 `-0.00000396`，该微小负值应视作数值误差量级，不是有意义的负转角。

native `robotwin_root/envs/turn_switch.py::check_success` 要求：

```python
limit = self.switch.get_qlimits()[0]
return self.switch.get_qpos()[0] >= limit[1] - 0.05
```

本例 qlimit 上限为 `0.5410520434`，成功阈值为 `0.4910520434`。源轨迹 qpos 没有达到该条件。

专家动作调用 `grasp_actor(self.switch, ..., pre_grasp_dis=0.04)`。base0 的编号映射来自 `robotwin_root/envs/utils/create_actor.py::create_sapien_urdf_obj` 对资产子目录数字排序，映射到 `assets/objects/056_switch/100880/model_data.json`。该资产 contact point 0 绑定 `link_1`，按 `ArticulationActor.get_point` 的“link 世界矩阵 × 缩放后的局部 contact 矩阵”复算，初始专家参考点为 `(0.168413, 0.024799, 0.817836)` m。这个参考点不是 native 成功判据。

plan 7 一个有冲量的触点为 `(0.161925, 0.036597, 0.850085)` m，较专家参考点高约 `32.25` mm；到 plan 20，最近的有冲量触点约高 `44.81` mm。结合 qpos 被维持在下限，轨迹符合“作用位置或方向未形成有效开关动作”的解释；仅凭这些接触采样不能证明唯一因果，也不能认定换成一次 165 就能纠正。

## press_stapler：接近对象，但落点横向超出成功区域

该任务资产是静态 actor，并无可观测的订书机铰链 qpos。native 成功条件检查夹爪与对象接触点的位置，不能解释成“实际下压行程不足”。源码为 `robotwin_root/envs/press_stapler.py::check_success`：

```python
stapler_pose = self.stapler.get_contact_point(2)[:3]
positions = self.get_gripper_actor_contact_position("048_stapler")
for position in positions:
    if (np.all(np.abs(position[:2] - stapler_pose[:2]) < [0.03, 0.03])
            and abs(position[2] - stapler_pose[2]) < 0.03):
        self.stage_success_tag = True
        return True
```

因此必须满足 `|dx| < 30 mm AND |dy| < 30 mm AND |dz| < 30 mm`，是严格逐轴立方体条件，不能用欧氏半径 30 mm 替代。`_base_task.py::get_gripper_actor_contact_position` 遍历匹配对象和夹爪的所有候选点，并不要求冲量非零。`stage_success_tag` 会锁存成功；源 episode 的最终 false 表明 native 判据未锁存成功。

`Actor.get_contact_point(2)` 委托 `Actor.get_point`，源码在 `robotwin_root/envs/utils/actor_utils.py`。base1 数据来自 `robotwin_root/assets/objects/048_stapler/model_data1.json`。该资产 `scale=[0.05,0.05,0.05]`，contact point 2 的局部平移为 `(0,0.8040500283,0.6493999958)`。源初始 actor pose 为：

```text
p = (-0.1037018672, -0.0022971700, 0.7409999967)
q_wxyz = (-0.4236997068, -0.4236997068, 0.5661082864, 0.5661082864)
```

与 native 相同的转换顺序为：

```python
local_matrix = asset["contact_points_pose"][2].copy()
local_matrix[:3, 3] *= asset["scale"]
world_matrix = actor_world_matrix @ local_matrix
target_xyz = world_matrix[:3, 3]
```

复算目标为 `(-0.1348548706, 0.0068565867, 0.7812024981)` m。上述片段表达矩阵算法；可直接运行的纯标准库实现见 `recompute_failure_diagnosis.py::world_point`，使用日志 wxyz 四元数展开旋转矩阵。

fixed97 的 plan 8/9 TCP 正在下降，z 分别为 `0.8713/0.8497` m。plan 10 z 到 `0.8105` m 后几乎停止，出现多组候选接触，但最小 separation 为 `+0.331` mm，全部冲量仍为零；plan 11 也无非零冲量。plan 12 首次记录微小非零冲量，TCP 仍为 `(-0.0891, 0.0009, 0.8097)` m。plan 20 TCP 为 `(-0.0869, 0.0001, 0.8089)` m，后续只有小幅移动。

下表在每个采样 plan 的全部候选点中，选取最大逐轴绝对误差最小的点，展示其逐轴偏差；这仅用于归纳，JSON 同时对每一个候选点逐一计算原生逐轴条件。

| plan | 候选点 x (m) | dx (mm) | dy (mm) | dz (mm) | 逐轴条件 |
| --- | --- | --- | --- | --- | --- |
| 10 | -0.094989 | +39.87 | -2.65 | -6.69 | x 超出 |
| 11 | -0.094494 | +40.36 | -5.60 | -6.76 | x 超出 |
| 12 | -0.093781 | +41.07 | -7.98 | -23.22 | x 超出 |
| 20 | -0.095314 | +39.54 | -14.35 | -23.16 | x 超出 |
| 50 | -0.094162 | +40.69 | -13.37 | -7.71 | x 超出 |

所有已记录 plan 的候选点均未进入 native 三轴窗口。主要可见偏差是触点在世界 x 方向偏正约 40 mm，比允许值多约 10 mm；这支持落点偏移的解释。不能由“接触候选出现”推断已经到了正确目标，也不能把故障简单归结为接触后力度不足。重规划采样并不覆盖所有物理子步，精确全程 native 结果以 episode 的 success 为准。

## 已预定的有限窗口

以 [PROTOCOL.json](PROTOCOL.json) 和 [CASES.json](CASES.json) 为执行规格，共 24 rollouts，每任务 12 个窗口。窗口以 `(起始 plan，连续长度)` 表示，只在窗口内使用 165，其余使用 97；全部编号从 1 开始。

| 任务 | 单 plan（8 个） | 短窗口（4 个） |
| --- | --- | --- |
| turn_switch | 1, 4, 5, 6, 7, 8, 12, 20 | (5,2), (5,4), (6,2), (6,4) |
| press_stapler | 1, 4, 8, 9, 10, 11, 12, 20 | (8,2), (8,4), (10,2), (10,4) |

plan 1 是 cold-start 检查，plan 4 是共享固定 anchor。switch 的 5 保留了首次候选接触之前的动作入口，6 是首次候选状态且是首个采样受力前的入口，7/8 覆盖有负载后的早期状态。stapler 的 8/9 覆盖下降与候选接触前动作，10/11 覆盖候选接触后的停滞及首次采样受力前动作，12 覆盖首次采样受力后的动作。选择 12 而非 15，增加了相位信息；20 仍保留较晚停滞重试。

2/4 plan 窗口有意重叠，用于比较干预开始时机与持续长度。它们不是 24 个独立场景。既然窗口是在已知失败轨迹上定位，应完整报告所有预定候选和额外计算开销；即使发现可救回的窗口，也只能说明这两个开发场景存在该混合干预的可行性。它不证明在新轨迹中能在线识别窗口，不是代表性成功率，也不是全局最优调度。全程 165 失败既不排除混合可能，也不为混合成功提供证据。
