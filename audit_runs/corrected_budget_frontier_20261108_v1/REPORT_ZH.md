# 修正后的预算—质量—速度范围探索

本轮问题：原始 ACS 在 global60/global75 下表现差，是否主要是刷新位置不合理？如果允许 exchange、步长加权或末步保护，低预算能走多远，是否值得扩大每次 plan 的动态预算选择范围？

**本地渲染状态更新（2026-11-08晚）：已恢复。**用户切换到非MIG H100 80GB后，进一步用项目内580.95.05图形运行库补齐GLX/EGL/Vulkan路径。CUDA、原版RoboTwin自检和64×64相机拍摄全部通过。下文早期MIG/缺库阻塞记录保留作历史证据，以[此次成功报告](sr_preflight/nonmig_graphics_overlay_20261108_v1/REPORT_ZH.md)为当前状态。尚未产生新SR episode。

## 已完成结果（2026-11-08 18:39）

19个分支全部完成；24个开发状态评估误差、8个状态交错计时，worker退出码0，自动分析完成。耗时47.7分钟（包含模型加载与编译）。原始结果和分析文件的完成记录哈希已读回验证。

| 方案 | fresh调用 | 前8动作平均RMSE | P95 | 动作循环ms |
|---|---:|---:|---:|---:|
| 原global50 | 165 | 0.002733 | 0.003653 | 23.995 |
| exchange138 | 138 | 0.002907 | 0.004755 | 20.240 |
| weighted fixed124 | 124 | 0.003156 | 0.005398 | 18.276 |
| terminal111 | 111 | 0.004559 | 0.009259 | 16.491 |
| terminal97 | 97 | 0.004086 | 0.006973 | 14.519 |
| 原global75 | 97 | 0.062792 | 0.096685 | 14.530 |
| global75单exchange | 97 | 0.064490 | 0.104355 | 14.542 |

**原global75的失败不能代表97调用的极限。** terminal97将平均RMSE降低约93.5%，但仍比G50高约49.5%，最差状态误差0.0190（G50同状态0.00441）。单exchange没有救回G75；terminal方案同时放开每层额度、重排刷新位置并保护末步，不能将改善全部归因于某一个位置或末步保护这一个因素。

97档相对同batch G50，动作循环约1.65×、完整plan约1.14×（75.27 vs85.86ms；逐状态延迟比均值降低12.33%）。这只是本轮8状态的测量，且不含动态信号/控制器开销。G50完整plan的跨batch均值为85.86—92.71ms，动作循环只有23.98—24.03ms；同调用的修正G50出现约5.5%的完整plan差异，因此不能将这些小幅整调用差异当成mask优化的确定收益。完整原始时延已保留，不跨batch直接计算优势。

**更贴近每次plan动态预算的诊断：**固定四档`97=terminal、124=weighted fixed、138=exchange1、165=原G50`，每档只允许一个mask，不加入Full300。事后最优选择平均调用123.67（比165减少25.05%），平均RMSE0.002736，接近固定G50的0.002733；7/8条episode在三个采样阶段使用不同预算。同episode内保留相同预算直方图、随机打乱阶段分配，误差期望为0.0030375。该诊断显示了plan级选择空间，但它读取了真实误差，没有训练控制器，也没有执行动态闭环。

每次移除一整条episode重新计算，cap124下oracle/G50误差比为0.9806—1.0138；这是敏感性分析，不是预测器的泛化验证。原始8条episode的三个离线状态也不能替代动态策略改变轨迹后的闭环评估。

下一轮新增闭环候选确定为**weighted fixed124和terminal97**，用原G50与exchange138作配对对照。暂不优先修正G50或terminal111：前者没有明确质量优势，后者本轮均值和尾部均差于97档。先核实低档闭环可用性，再以这些更强固定方案为基线研究世界—动作计算价值信号。

- [19方案完整表](attempts/local_20261108_01/REPORT_ZH.md)
- [全部候选的误差—速度及oracle分析](attempts/local_20261108_01/analysis/HEADROOM_ZH.md)
- [仅改变预算、每档固定一个mask的plan级分析](attempts/local_20261108_01/analysis/per_plan/REPORT_ZH.md)
- [图](attempts/local_20261108_01/analysis/frontier.png)

新的SR仍未运行。进一步比对已确定：历史SCO成功任务是整张H100 80GB，创建容器时指定`NVIDIA_DRIVER_CAPABILITIES=all`；本地实际分配为H100 MIG 3g.40gb，且缺NVIDIA图形库。H100 MIG不支持Vulkan，因此不能仅靠补库或在当前shell里export来恢复SAPIEN。详见[本地与SCO差异](sr_preflight/SCO_LOCAL_DIFFERENCE_ZH.md)。

## 已有证据

相同12任务×20场景的配对闭环结果：

| 方法 | 每次 plan 的 fresh 层调用 | 成功数 / 场景数 | SR |
|---|---:|---:|---:|
| Full | 300 | 212/240 | 88.33% |
| global50 | 165 | 214/240 | 89.17% |
| 原始 global60 | 138 | 181/240 | 75.42% |
| restore1 | 139 | 209/240 | 87.08% |
| exchange1 | 138 | 211/240 | 87.92% |

来源：[cache_repair_rollout 完整报告](../cache_repair_rollout_20261030_v2/results/REPORT_ZH.md)。exchange1 比原始 G60 提高12.50个百分点，固定调用数不变；相对 G50 差−1.25个百分点，探索性配对区间为[−4.58,+1.67]个百分点。不能据此证明非劣效，但足以否定“原始G60失败就说明138调用不够”的解释。

原始 G75 只找到142个已完成场景，成功2个（1.41%）；同142场景 G50 为122/142（85.92%）。这不是完整240场景结果，且没有对应的修正G75闭环实验。来源：[G75配对子集](../static_rollout_resume_20261028_v2/GLOBAL75_PARTIAL_COMPARISON.json)。

124调用已有良好离线迹象。在同一批24个screen状态中，原G50的前8动作RMSE均值为0.0044052；原G65/124为0.0339517；fixed weighted124为0.0041941，free weighted124为0.0038290。这些均值不表示每个状态都改善，也不表示SR已恢复。来源：[allocation报告](../acs_allocation_20261101_v1/results/REPORT_ZH.md)。

离线改善并不自动变成SR提升：weighted138与exchange138在另一批120个配对场景中均为104/120，G50为108/120。来源：[weighted138闭环报告](../weighted138_sr_20261104_v1/results/REPORT_ZH.md)。

## 已有同机速度范围

本地H100 MIG 3g.40gb、同8个开发状态、每状态7轮交错计时的中位数再取均值：

| 方法 | 动作循环 | 完整 plan |
|---|---:|---:|
| G50/165 | 24.018 ms | 88.192 ms |
| exchange1/138 | 20.235 ms | 85.165 ms |
| 延迟下降 | 15.75% | 3.43% |

来源：[本地v2计时](../world_action_value_probe_20261108_v2/attempts/local_20261108_01/SUMMARY.json)。完整plan包含CPU已解码观测搬运、原生world prefill、动作计算与CPU动作返回，不含模拟器、磁盘读取、模型加载和编译。

因此目前138—165双档的端到端速度范围很窄。两个独立计时量相减估计非动作部分约64.17ms，若它保持不变且把动作计算理想化为零，完整plan的粗略乐观界限约1.374×（延迟下降27.23%）。这是近似成本分解，不是可实现或实测速度，也不约束进一步优化world prefill的方案。

## 本轮固定扫描

[候选库](SCHEDULES.json)共19个独立mask：Full300；165/138/124/111/97各档原ACS、等预算exchange、fixed-quota weighted；额外保留free weighted124与terminal plain111/97。

已有mask逐位复用；新111/97修正仅使用原36校准状态相似度和事先固定的积分步长权重，不读取本轮动作误差或成功标签。所有mask都保留公共33次前缀，每步至少一次fresh调用。exchange165使用既有weighted exchange，低档使用plain directed exchange toward G50；这是一组相关修正，不能冒充完全相同的单一优化目标。

[固定输入](COHORT.json)：原8个smoke任务的同8条episode，各取1/4、1/2、3/4处状态，共24个已暴露开发状态；只在原8个1/4处状态计时。所有臂使用相同观测和噪声，同backend compiled Full为误差参照。这些数据用于探索有限候选库的边界，不是新的盲测。

[协议](PROTOCOL.json)：每batch包含Full/G50双锚和最多4候选；按种子随机交错7轮，动作循环重复3次；编译和图捕获排除在计时外。报告同batch相对G50的耗时比及跨batch锚点漂移。所有候选误差如实保留，差候选不会触发质量门槛中止实验。

## 闭环执行限制与后续判定

本地无模型实测：CUDA计算通过；SAPIEN渲染失败，报缺少`libGLX_nvidia.so.0`及`failed to find a rendering device`。因此当前容器可完成离线模型扫描，不能直接运行RoboTwin闭环SR。证据：[renderer/result.json](sr_preflight/renderer/result.json)及[instrumented.log](sr_preflight/renderer/instrumented.log)。本轮没有提交SCO。

离线扫描后，按误差与真实耗时保留少量低预算修正版，与G50、exchange138在支持渲染的机器上用同场景配对测SR。若124/111仍有较好闭环表现，就扩大每次plan的预算集合；若低档静态SR下降但状态间收益有互补，再检验世界—动作信号能否识别应加预算的plan。若修正低档仍差，或完整plan节省很小，就收缩候选范围并重新评估优化world prefill的必要性。

本报告中的SR均为历史已完成静态策略结果。新扫描的RMSE、有限候选事后选择和速度测量都不能称为动态SR上限。每episode事后挑一个静态策略的成功并集也不是每plan切换策略的上限，因为切换会改变后续轨迹。

## 本次执行与自动分析

本地attempt：`local_20261108_01`，2026-11-08 17:51（Asia/Shanghai）启动，单GPU；先97、再111、124、138/165，5个batch均有Full/G50双锚。采集代码与输入manifest SHA256为`f712ac57b375560dd8efd2289ca55b8003d53c9a75669dd95b50f93106481d6c`。当前状态以[PROGRESS.json](PROGRESS.json)与[worker日志](jobs/local_20261108_01/worker.log)为准，不能仅凭本段认为运行已完成。

扫描完成后，[finish_analysis.py](finish_analysis.py)自动调用[analyze_headroom.py](analyze_headroom.py)。状态见[analysis_status.json](jobs/local_20261108_01/analysis_status.json)。采集失败时保留错误并停止分析，不使用不完整样本生成完整结论。

预定输出（仅在对应COMPLETE记录出现后视为完整）：

- 原始19方案质量/速度表：`attempts/local_20261108_01/REPORT_ZH.md`与`SUMMARY.json`。
- 配对差异与离线oracle诊断：`attempts/local_20261108_01/analysis/HEADROOM_ZH.md`、`HEADROOM.json`与CSV。
- 速度—误差及oracle图：`attempts/local_20261108_01/analysis/frontier.png`、`frontier.pdf`。

离线oracle分别检查“每个预算只有一个固定weighted mask”的6档集合与全部19mask集合，在24状态的总计算量限制下最小化RMSE。后者同时改变预算和更新位置，不能把收益全部归给动态预算。与oracle使用相同完整mask直方图的随机分配给出全局和任务内的精确期望；这些诊断没有训练控制器或测闭环SR，也没有计入部署信号开销。
