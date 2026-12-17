# 第二轮质量引导动态预算：冻结结果对照

固定主模型 **augmented/world_action** 在阈值0.5下未通过预定离线筛查。
按预定 world→prefix→phase 顺序的探索性 rollout 候选：**无**。
主模型结论与探索性候选选择分别报告；辅助模型不会被改称主模型。筛查只使用阈值0.5，0.25/0.75仅描述，不参与选择。

本报告只汇总已有冻结预测，不重新训练、调参或选择阈值。全部结果属于重复使用的开发状态，**不是新rollout SR，也不是整机实际加速**。

配对数据：42个状态、10个场景组；补充：32个普通97候选、10个场景组。合并15个场景组；同场景旧/新候选在外折中一起排除。

## 固定阈值0.5的功能与计算量

表中“全部/后续”分别指全部保存状态与index>0的后续plan。旧版只比较quality_bce，旧成对损失变体不混入。所有获取165的状态都累计232次block，即使最后保留97。

|流程|输入|全部救回/伤害|后续救回/伤害|净救回 全部/后续|获取165 全部/后续|平均block 全部/后续|
|---|---|---:|---:|---:|---:|---:|
|旧PCA3|phase_action|3/2|0/1|1/-1|31/21|196.64/185.59|
|旧PCA3|prefix_action|3/3|0/3|0/-3|29/20|190.21/181.38|
|旧PCA3|world_action|3/3|0/3|0/-3|29/20|190.21/181.38|
|full paired-only|phase_action|4/2|0/1|2/-1|26/16|180.57/164.50|
|full paired-only|prefix_action|5/2|1/1|3/0|28/18|187.00/172.94|
|full paired-only|world_action|5/2|1/1|3/0|29/19|190.21/177.16|
|full augmented|phase_action|4/2|0/1|2/-1|42/32|232.00/232.00|
|full augmented|prefix_action|5/2|1/1|3/0|42/32|232.00/232.00|
|full augmented|world_action|5/2|1/1|3/0|42/32|232.00/232.00|

## 低候选质量与已付费成对排序

低候选AUC/Brier只用97候选的留场景外预测；旧报告的candidate_metrics混合97/165，因此这里从冻结PREDICTIONS重新计算97指标。排序准确率仅在结局不同的14对上检查，包括未实际触发获取的离线诊断对；这些未获取的165信息不进入退出决定。

|流程|输入|97 AUC 全部/后续|97 Brier 全部/后续|成对排序正确/结局不同对数|救回对正确|伤害对正确|
|---|---|---:|---:|---:|---:|---:|
|旧PCA3|phase_action|0.2938/0.3542|0.3626/0.4024|9/14|4/7|5/7|
|旧PCA3|prefix_action|0.3312/0.3698|0.3566/0.3949|8/14|4/7|4/7|
|旧PCA3|world_action|0.3750/0.3802|0.3582/0.3985|8/14|4/7|4/7|
|full paired-only|phase_action|0.0063/0.0000|0.5466/0.6583|9/14|4/7|5/7|
|full paired-only|prefix_action|0.0031/0.0000|0.4930/0.5875|10/14|5/7|5/7|
|full paired-only|world_action|0.0000/0.0000|0.4435/0.5225|10/14|5/7|5/7|
|full augmented|phase_action|0.1938/0.0729|0.2399/0.2568|9/14|4/7|5/7|
|full augmented|prefix_action|0.2031/0.0885|0.2338/0.2477|10/14|5/7|5/7|
|full augmented|world_action|0.1875/0.0625|0.2308/0.2436|10/14|5/7|5/7|

## 补充数据与表示变化分别发生了什么

下表固定输入family，分别比较旧PCA3→full paired-only、full paired-only→full augmented。正的净救回差表示更多净救回；负的获取次数差表示更少付费。第一项同时改变表示和两头训练，不能单独归因于取消PCA；第二项仅给退出头加入普通97监督，排序头数据不变。

|比较|输入|全部净救回差|后续净救回差|获取次数差|平均block差|
|---|---|---:|---:|---:|---:|
|旧PCA3→full paired-only|phase_action|+1|+0|-5|-16.07|
|旧PCA3→full paired-only|prefix_action|+3|+3|-1|-3.21|
|旧PCA3→full paired-only|world_action|+3|+3|+0|+0.00|
|full paired-only→full augmented|phase_action|+0|+0|+16|+51.43|
|full paired-only→full augmented|prefix_action|+0|+0|+14|+45.00|
|full paired-only→full augmented|world_action|+0|+0|+13|+41.79|

## 第一个预定外折的CPU预测头耗时

只计单样本CPU标准化、kernel和logistic预测，排除GPU特征提取、传输、video prefill、模拟器与文件IO；不得当成完整inference耗时。旧PCA3没有同口径头耗时。

|流程|输入|留出场景|退出头 mean/p95 ms|付费排序 mean/p95 ms|
|---|---|---|---:|---:|
|full paired-only|phase_action|click_alarmclock/0|0.0559/0.0588|0.0492/0.0503|
|full paired-only|prefix_action|click_alarmclock/0|0.4294/0.4431|0.1970/0.2084|
|full paired-only|world_action|click_alarmclock/0|5.1650/5.1889|2.1976/2.2178|
|full augmented|phase_action|click_alarmclock/0|0.0749/0.0807|0.0498/0.0527|
|full augmented|prefix_action|click_alarmclock/0|0.6953/0.7102|0.1972/0.2103|
|full augmented|world_action|click_alarmclock/0|9.2794/10.0629|2.3342/2.5061|

## 普通97候选：来源后端分层

仅augmented模型的补充候选留场景外预测。后端是来源动作实际执行后端，不是本轮特征重放后端。普通候选没有165结局，不能计算其救回，也不能从其获取率推出部署速度。

|输入|来源后端|候选/场景|成功候选|AUC|Brier|阈值0.5请求高预算|
|---|---|---:|---:|---:|---:|---:|
|phase_action|全部|32/10|15|0.2824|0.2925|32|
|phase_action|compiled_actionloop_prefillgraph|12/5|3|0.3333|0.2157|12|
|phase_action|eager_shared_first30|20/5|12|0.2708|0.3387|20|
|prefix_action|全部|32/10|15|0.3255|0.2891|32|
|prefix_action|compiled_actionloop_prefillgraph|12/5|3|0.3333|0.2100|12|
|prefix_action|eager_shared_first30|20/5|12|0.2917|0.3366|20|
|world_action|全部|32/10|15|0.3059|0.2887|32|
|world_action|compiled_actionloop_prefillgraph|12/5|3|0.3333|0.2100|12|
|world_action|eager_shared_first30|20/5|12|0.2604|0.3359|20|

## 两个后续plan救回样本的定位

两例均是真实来源97失败、165成功。旧版使用q165>q97比较，新版使用独立排序偏好pref165>0.5；两者不是同一个标度。表中未获取时的q165/pref仅用于离线排错，线上不会读取。

|样本|流程|输入|q97|旧版q165|新版pref165|获取165|选165|结果/错过原因|
|---|---|---|---:|---:|---:|---|---|---|
|handover_block/3/p1|旧PCA3|phase_action|0.801410|0.802322|—|否|否|未获取：97被判足够好|
|handover_block/3/p1|旧PCA3|prefix_action|0.727344|0.728077|—|否|否|未获取：97被判足够好|
|handover_block/3/p1|旧PCA3|world_action|0.794408|0.795223|—|否|否|未获取：97被判足够好|
|handover_block/3/p1|full paired-only|phase_action|0.596966|—|0.499066|否|否|未获取：97被判足够好|
|handover_block/3/p1|full paired-only|prefix_action|0.379084|—|0.514522|是|是|正确选中可救回候选|
|handover_block/3/p1|full paired-only|world_action|0.321210|—|0.514171|是|是|正确选中可救回候选|
|handover_block/3/p1|full augmented|phase_action|0.360377|—|0.499066|是|否|已获取但排序未选165|
|handover_block/3/p1|full augmented|prefix_action|0.355652|—|0.514522|是|是|正确选中可救回候选|
|handover_block/3/p1|full augmented|world_action|0.353173|—|0.514171|是|是|正确选中可救回候选|
|hanging_mug/8/p6|旧PCA3|phase_action|0.344937|0.344885|—|是|否|已获取但排序未选165|
|hanging_mug/8/p6|旧PCA3|prefix_action|0.353892|0.353860|—|是|否|已获取但排序未选165|
|hanging_mug/8/p6|旧PCA3|world_action|0.312694|0.312674|—|是|否|已获取但排序未选165|
|hanging_mug/8/p6|full paired-only|phase_action|0.266378|—|0.498646|是|否|已获取但排序未选165|
|hanging_mug/8/p6|full paired-only|prefix_action|0.257363|—|0.498731|是|否|已获取但排序未选165|
|hanging_mug/8/p6|full paired-only|world_action|0.254519|—|0.499427|是|否|已获取但排序未选165|
|hanging_mug/8/p6|full augmented|phase_action|0.447986|—|0.498646|是|否|已获取但排序未选165|
|hanging_mug/8/p6|full augmented|prefix_action|0.426702|—|0.498731|是|否|已获取但排序未选165|
|hanging_mug/8/p6|full augmented|world_action|0.420256|—|0.499427|是|否|已获取但排序未选165|

## 描述性阈值0.25与0.75

以下全部展示，不依据这些结果替换0.5或挑选模型。

|流程|输入|阈值|全部救回/伤害|后续救回/伤害|获取165 全部/后续|平均block 全部/后续|
|---|---|---:|---:|---:|---:|---:|
|旧PCA3|phase_action|0.25|0/0|0/0|9/9|125.93/134.97|
|旧PCA3|prefix_action|0.25|0/0|0/0|8/8|122.71/130.75|
|旧PCA3|world_action|0.25|0/0|0/0|7/7|119.50/126.53|
|full paired-only|phase_action|0.25|4/2|0/1|19/9|158.07/134.97|
|full paired-only|prefix_action|0.25|4/2|0/1|19/9|158.07/134.97|
|full paired-only|world_action|0.25|4/2|0/1|20/10|161.29/139.19|
|full augmented|phase_action|0.25|0/1|0/0|2/0|103.43/97.00|
|full augmented|prefix_action|0.25|0/1|0/0|2/0|103.43/97.00|
|full augmented|world_action|0.25|0/1|0/0|2/0|103.43/97.00|
|旧PCA3|phase_action|0.75|3/2|0/1|34/24|206.29/198.25|
|旧PCA3|prefix_action|0.75|4/3|1/3|35/25|209.50/202.47|
|旧PCA3|world_action|0.75|3/3|0/3|34/24|206.29/198.25|
|full paired-only|phase_action|0.75|4/2|0/1|28/18|187.00/172.94|
|full paired-only|prefix_action|0.75|5/2|1/1|30/20|193.43/181.38|
|full paired-only|world_action|0.75|5/2|1/1|32/22|199.86/189.81|
|full augmented|phase_action|0.75|4/2|0/1|42/32|232.00/232.00|
|full augmented|prefix_action|0.75|5/2|1/1|42/32|232.00/232.00|
|full augmented|world_action|0.75|5/2|1/1|42/32|232.00/232.00|

## 固定结论与证据边界

报告主模型：augmented/world_action，阈值0.5，筛查未通过。固定入口条件：全部净救回>0、后续plan净救回>0、保存状态平均block<165。
探索性候选：无；符合入口条件的family按预定优先级为：无。这是对原结果candidate_selection的校验与转述，不是重新搜索。
即使候选通过，也仍需固定模型/阈值后在新场景完整rollout测试SR与真实规划耗时。当前标签对应当前候选后固定97的延续，不能直接推出反复动态决策的闭环结果。
所有学习输入均来自真实来源动作及当前/共享前缀状态表示，重放动作与terminal hidden不沿用来源结局。训练样本按结局平衡且场景少，质量分数不可直接当作部署成功概率。

## 输入hash

本次汇总读取以下冻结结果与配置；没有写入它们。

|文件|SHA256|
|---|---|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261115_v1/CASES.json|`e1bde18c7524d896a27b5262a0b4645eef156347817197b8722912a32e81e0c8`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261115_v1/results/PREDICTIONS.json|`27a0d3e839a821d99f48f368df4e2d27d35e41bcc1670c001090f14cf12eb8fe`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261115_v1/results/RESULTS.json|`d629c3528545a4c1a43f91ebfe4391005c2aa46d2822ebc57517f6a22cb9bdff`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2/ANALYSIS_PROTOCOL.json|`3ce3506ccc93292581fbafd2b4ed5a1a98c4cb7d5ae212138fcc98b2916645e8`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2/SUPPLEMENT_CASES.json|`d86bb028c6b743d165c528d4573903ac24c596b82c2d8d1238c575036f79baec`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2/jobs/COMPLETE.json|`704aad02bb6426b721b991d7df707bdf4841ef5b3b0d6d7823be9a3eac8dbdae`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2/results_augmented/PREDICTIONS.json|`bc2f8dba27fe496ada4b487ff0f386c6fdf1e2615bf694a9f248ab85026d2ee5`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2/results_augmented/RESULTS.json|`d7b4af968115e21d6cd61be2dae253df074677f7bcd9c2558d7251a03da7582b`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2/results_paired_only/PREDICTIONS.json|`d03ec10c1ce36ab07a3269246d11c2147d9eaf5b493aed627f1611f91ffad059`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2/results_paired_only/RESULTS.json|`ad253968caced394b61d0378b63727b8e82be28e47c924da25d3b605bfc41ab5`|
|/data/code/FastWAM/audit_runs/action_quality_gate_20261116_v2/summarize_v2.py|`81b14ce33c30dbf48914d250e066f3ff395956715a6283440ced384688b7d8d7`|
