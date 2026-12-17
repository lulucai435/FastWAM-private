# 当前技能阶段引导的一次预算升级

本地 H100 实验；每条 rollout 的不同 inference 可以使用不同预算。使用改进 ACS 两张固定执行表97/165，直接在当前动作推理前选一张。没有先计算97候选，没有新增去噪步骤，也没有训练模型。

两个任务为 `handover_block` 与 `hanging_mug`，各取三个新场景。任务种子分别从2026111700和2026112700按升序尝试，取原生专家程序可完成的前三个；不按FastWAM成功/失败筛选。三个分支共18条完整rollout：

| 分支 | 预算规则 |
|---|---|
| fixed97 | 每次97 |
| acquire_once | 首次满足接近/建立接触条件的后续plan165，其余97 |
| transport_once | 首次满足持续持物并离桌位移条件的后续plan165，其余97 |

全部首plan97，动态分支每条最多升级一次。未触发也保留，不搜索成功窗口。每个新场景先完成fixed97，再运行两个干预分支；升级前的观测、动作和阶段状态必须与共同基线相同，升级当次输入也必须相同。

当前阶段判据使用模拟器的物体/TCP/真实接触及因果历史，阈值见 `RULES_ZH.md`。这用于验证阶段条件是否有价值，不是已经训练出的WAM表征选择器。若交互组都在第2次plan触发，需要后续固定早期位置对照；不能仅据此归因到技能识别。

模型设置保持H32、每次执行8动作、10次去噪、sigma5、noise seed42、bf16、原有完整compiled ACS图。首次warmup验证每张表实际block次数、图重复输出和切换隔离，不计入常规推理延迟。每plan保存当前输入、动作、阶段观测、决策、选择器和模型耗时；每条保存完整视频。总rollout时长包含模拟器、warmup与诊断I/O，不能直接作为纯模型加速比。

入口：`bash runtime_env.sh launch_local.py <唯一attempt名>`。支持以新attempt恢复，已完成episode按来源和输入哈希核对后跳过；中断的episode从同一canonical场景重跑。不会自动启动其他旧实验。

运行中查看 `jobs/PROGRESS.json`、`jobs/CURRENT_CASE.json`、`runs/<task>/search/worker_<attempt>.log`；每完成一条更新 `results/REPORT_ZH.md` 与 `results/RESULTS.json`。完成18条写 `jobs/COMPLETE.json`，异常写 `jobs/FAILURE.json`。本目录与旧实验输出隔离。
