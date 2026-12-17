# 新四任务的范围、资产与成功条件

2026-11-19。本次先做 `stamp_seal`、`turn_switch`、`move_playingcard_away`、`press_stapler`，每任务两个原生新初始场景，按场景先 fixed97 后 fixed165，共 16 条 rollout。fixed165 包括首次 plan 在内全程使用 165。场景只按原生专家和重建准入，模型失败也保留；当前不部署任何阶段阈值或动态预算选择器。

## 与已有任务覆盖的关系

`low97_rescue_20261112_v2/PROTOCOL.json` 中六任务为 `click_alarmclock`、`place_burger_fries`、`handover_block`、`hanging_mug`、`put_bottles_dustbin`、`stack_blocks_three`。`skill_budget_cortex_20261117_v1/LOCAL_TASK_MAPPING_ZH.md` 的 42 配对点只有 10 个独立场景，其中交接 9 点、挂杯 28 点，任务和场景高度集中。

`corrected_budget_sr_20261109_v1/TASKS.json` 的静态 ACS 队列还包含 `adjust_bottle`、`beat_block_hammer`、`blocks_ranking_rgb`、`open_laptop`、`open_microwave`、`place_a2b_left`，合计 12 任务。本次四任务均在这 12 个任务之外。这是相对当前 ACS 队列的扩展，不声称它们从未被任何实验运行：早期 `b_shared_closed_loop_20261011_v2/trials20/attempts/parallel_Full_a1_02/task_reports/move_playingcard_away/summary.json` 已存在该任务的 Full 汇总；它不构成本次固定97/165结果。

## 本地资产

原生任务源码位于 `audit_runs/next_wam_20261022_v1/fastwam_source/third_party/RoboTwin/envs`。本次独立评估入口引用既有不可变环境和资产，不修改原生任务。

既有模型清单 `action_residual_acs_20261019_v1/BASE_EXECUTION_MANIFEST.json` 指向 `data/robotwin_h64_assets/release/robotwin_uncond_3cam_384.pt`（约 12 GB）及相邻 dataset stats；文件存在。物体目录 `data/robotwin_h64_assets/extracted_simulator/objects` 包含四任务所需 `100_seal`、`056_switch`、`081_playingcards`、`048_stapler`：刚体有 model_data 和 visual/collision 资产，开关有八组关节模型目录。仅检查本地文件与源码，没有从 checkpoint 证明任务掌握程度，也未据此宣称模型必能解决这些任务。

## 各任务对象、关键事件与原生成功判据

| 任务 | 对象与初始化 | 原生成功判据及边界 | 可扩展的过程观测 |
|---|---|---|---|
| `stamp_seal` | `seal` 为动态 `100_seal`，ID 从 0/2/3/4/6 取，质量 0.05；`target` 为同侧随机颜色、7 cm 见方的纯视觉薄片，初始平面距至少 10 cm；seal 初始 x 避开中心 5 cm | seal **原点**与 target 的 xy 误差各小于 1 cm，且左右夹爪均 open。没有 z、朝向、印章底面接触、盖印痕迹条件。target 无碰撞体，不能把它当成真实接触对象 | 抓持、提起、持物移动、目标对准、seal 与桌面建立支撑、释放；后段目标事件与首次接近分开记录。专家只提供候选流程，模型实际过程需由轨迹确认 |
| `turn_switch` | `switch` 为固定根部的 `056_switch` 关节体，model_id 0–7；x ∈ [-.25,.25]，y ∈ [0,.1]，z ∈ [.81,.84]，姿态随机；专家按朝向选手 | `switch.get_qpos()[0] >= switch.get_qlimits()[0][1] - .05`。不要求夹爪释放或持续接触；模型 ID与关节限位要逐场景保留 | 手与具体关节 link 接触、接触中关节开始移动、qpos 向限位演进；固定根位姿不能替代关节进度 |
| `move_playingcard_away` | `playingcards` 为动态 `081_playingcards`，ID 0/1/2；初始 abs(x) ∈ [.05,.1]，y ∈ [-.2,.05]，姿态随机；左右手由初始 x 选取 | `abs(world_x) > .23` 且双夹爪 open。没有 z、支撑状态、拖动路径或方向判据；物体离桌也可能满足位置条件 | 建立侧向接触／抓持、持续水平移动、释放。专家调用 grasp_actor 后横移约 .3 m，不能将该环境直接声称为纯推任务 |
| `press_stapler` | `stapler` 为静态 `048_stapler`，ID 0–6；x ∈ [-.2,.2]，y ∈ [-.1,.05]，姿态随机；顶部接触点为 contact_point(2) | 夹爪与 actor 的接触位置距顶部指定点 xyz 各小于 .03 时，`stage_success_tag=True` 后锁存。没有订书机构关节形变或真实装订判据，也不要求释放 | 从上方接近、手型闭合、顶部实际接触；静态物体的位移不能作交互是否发生的指标，需保留真实接触点 |

`stage_success_tag` 在 `Base_Task._init_task_env_` 中初始化为 False；其余三个任务成功条件只访问在 load_actors 中建立的对象与当前机器人/物理状态。这四任务均不依赖仅由 expert `play_once` 创建的额外成功判定字段。按压完成会修改锁存字段，诊断观察器不得额外调用 `check_success()`。

作为对照，`open_laptop` 的成功判定依赖 expert 设置的 `arm_tag`，现有 scene_state 有原生姿态规则恢复；`put_object_cabinet` 还依赖 `origin_z`。本次采用上述四个无需这种额外恢复的任务。`open_microwave` 虽无需 expert-only 字段，但已在原 12 任务中，故不占本轮名额。

## 初始化与解释约束

原生 setup 会按 seed 生成物体型号与姿态；每个已准入场景在两分支使用相同 instruction、scene seed、初始观测和 actor state，并恢复同一 rollout RNG。专家或重建失败只按预先记录的准入规则推进候选种子，不能根据 fixed97/fixed165 成败替换场景。

观察器保存全程对象位姿、关节状态、左右 TCP、夹爪命令及可读的实际关节、接触对和初始对象状态。`stamp_seal.target` 仅作几何参照；`turn_switch` 应读关节 qpos 和 link 位姿；静态订书机应读接触点。夹爪命令、实际夹爪关节和真实物体接触分别记录，不能互相替代。

这些过程包含早期瞬时接触、持续侧向运动、关节转动以及后期对准释放，有助于离开“首次靠近”单一时刻。当前只能说明采样覆盖不同交互结构；需要先确认模型到达了相应状态，再用配对干预验证预算时机。两场景/任务的 pilot 不支持任务总体成功率或动态选择器泛化结论。
