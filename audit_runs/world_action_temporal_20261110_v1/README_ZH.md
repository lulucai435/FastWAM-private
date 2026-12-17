# 跨 plan 世界—动作计算价值实验

本版本实现“一条 rollout 中，每次 inference 单独分配预算”。前33次 fresh block调用提供共同前缀；读取信号后仅执行97或165档剩余suffix。固定138档是同一backend下的静态对照。

新信号固定当前动作 Q/K/V，分别读取当前与上一次plan的世界K/V；两个分支使用相同8个query、attention实现和张量布局。读取差异经当前输出投影与gate后，以当前残差RMS归一化；分母下限只在训练集拟合。上一plan的世界K/V、残差和mask复制到独立缓冲区，避免被CUDA Graph下一次调用覆盖。episode、指令、形状或可见性改变时清空历史，所有动态方法回退165；固定方法保持自身预算。

## 自动流程

1. 等待 `world_action_dynamic_20261110_v1` 原pilot完成，并确认本地GPU空闲。使用独立目录、CUDA编译缓存和进程锁，不提交SCO。
2. 先用原生expert准入并冻结4任务×13个全新场景，排除旧实验种子。全局scene ID 0–2训练、3校准、4–5确认、6–10新SR、11–12备用确认。准入阶段不执行模型策略，也不作为SR。
3. fixed165 teacher运行训练、校准场景，连续维护plan历史。每个plan先原子保存输入图像、proprio、原始noise和特征，再从同一前缀计算97/165/full300标签；只有165动作进入环境。首次plan没有时间差分标签。有效plan实际收集成本496次block调用，其中331是离线shadow成本。
4. 用episode与任务平衡的ridge训练。外层leave-task OOF评估；alpha只由内层训练任务选择。主要模型41个基础特征加1个新信号；简单对照在baseline41、motion8、baseline+世界变化、baseline+残差变化中由训练OOF选出。所有模型和阈值在确认前冻结。
5. 校准只读取预测分数，以138次平均调用为目标，包含首次plan回退165的成本；阈值不小于0、并列取低预算。不强行给预测无收益的状态增加计算，也不保证分布漂移后的实际平均成本恰好138。
6. 训练无增益或与简单对照的选择≥99%相同则停止。否则对预先指定8对相邻plan测速：每任务训练scene0/1的plan1，7轮交错完整infer调用，强制执行97、比较有无probe时动作完全相同。拟合决策、数据传输和历史复制包含在耗时中；8个case的中位耗时相对增量均值超过5%则停止，等待一次实现优化。
7. 独立确认集需同时优于同episode、同预算直方图随机分配，并对最强简单对照有增量。用任务与完整episode分层bootstrap1000次；置信区间跨0时最多增加一次预留确认，模型始终冻结。仍不明确则停止。额外检查实际阈值策略相对其同直方图随机分配有正增益，且与简单对照选择不同。
8. 通过后运行120个新闭环rollout：temporal、simple、random、fixed97、fixed138、fixed165，各4任务×5scene。报告SR、实际calls、完整plan耗时和分配比例；实际差距超过1 call/plan不称近似等预算。样本量不支持非劣效结论。

同计数排序仅用于离线诊断：冻结分数后，在每个完整episode内匹配高预算次数，避免模型间花费不同造成虚假增益。该分析会看到完整episode的分数，**不是可部署策略**。在线策略只使用当前特征、前一plan缓存和冻结阈值；报告另列实际因果阈值策略。

## 运行与恢复

后台入口：`.venv/bin/python audit_runs/world_action_temporal_20261110_v1/launch_local.py <唯一attempt名>`；前台入口：`bash audit_runs/world_action_temporal_20261110_v1/worker.sh <唯一attempt名>`。完成CPU检查、`seal.py`冻结后启动；worker先排队，最长18小时，GPU阶段总上限48小时。失败会保留日志和退出码；Python队列或流水线失败另写 `jobs/FAILURE.json`，不会把失败标为实验完成。修复代码需创建新版本，不能修改已封存版本。

已完成episode必须通过输入场景、manifest、模型、mask、warmup gate、视频与数据文件校验后才能跳过。中断episode从规范初始场景完整重跑，不接续丢失的历史。全局scene ID跨phase稳定，视频、数据与episode记录一一对应。负结果门控也会生成报告，但明确没有完成SR验证。

状态看 `jobs/QUEUE_STATUS.json`、`jobs/PROGRESS.json`；模型看 `deployment/FIT.json`；门控看 `analysis/`；最终结果看 `results/REPORT_ZH.md` 与 `results/SUMMARY.json`。

CPU检查：`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=data/robotwin_h64_assets/runtime_numpy126_v1 .venv/bin/python audit_runs/world_action_temporal_20261110_v1/test_temporal.py`。真实CUDA/backend与render检查在独占GPU后执行；CPU通过不代表新信号有效。
