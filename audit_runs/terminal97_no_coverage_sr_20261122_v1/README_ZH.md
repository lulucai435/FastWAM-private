# 固定97取消逐步覆盖约束：120场景SR

执行表来自 terminal97_step_coverage_ablation_20261122_v1 的相似度目标最优解。唯一优化条件变化：不再要求每个去噪步至少一层重算。仍是总97、首末步全30、第二步前三层重算。每步重算数为30/3/0/0/4/2/22/6/0/30。

运行全12任务各10个原始初始场景；每次plan始终用同一张新97表，没有动态预算，没有仅挑失败案例。历史原97成功102/120，按相同初始状态逐条比较救回与退化，不覆盖旧实验文件。

原运行器validate_mask拒绝全复用步。本目录runtime_no_coverage.py只放宽该检查，ActionLoop及后面的计算代码与旧版逐字符相同；相同输出头与去噪scheduler仍执行，不把全复用步当成跳过scheduler。

每任务独立评测进程；首个新prompt验证300位置/97实际fresh、同mask eager/compiled一致性与graph重放。模型使用原compiled CUDA Graph与每plan新视频prefill。每场景验证相机、机器人与actor哈希、指令和初始化随机状态。记录每plan动作向量、机器人状态、输入哈希、用时、实际预算以及完整视频。

入口：launch_local.py；当前尝试local_01。中断后以新attempt名启动，验证已完成场景后续跑；初始化/系统错误作为缺失并停下，不计失败。

- 任务日志：runs/<task>/terminal97_no_coverage_cg/worker_local_01.log
- 当前任务进度：jobs/0/PROGRESS.json
- 总计与逐例结果：results/RESULTS.json、results/PAIRED_OUTCOMES.csv
- 中文结果：results/REPORT_ZH.md（每完成一条更新）
- 最终完成回执：jobs/0/COMPLETE.json

历史基线不是同时间重新跑的对照，不将跨运行用时直接报告为严格加速比。所有场景均已被探索，本次是调度约束消融，不是新场景泛化证明。
