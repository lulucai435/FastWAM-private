# v3划分与监督审计

本轮主分析维持v2的LOSO，唯一受控改动是：质量头训练加入实际165候选及其真实结局。三输入家族、正则、完整表示、阈值、独立付费排序头和筛查条件保持不变。不要用新的分组结果替换旧划分下未通过的模型。

质量头训练时读取训练scene的97/165候选，在线获取165之前只评价测试状态的97候选。这不会造成高预算信息泄漏；但同scene的两个预算、不同plan、补充候选必须全部一起留出。测试高动作、差分或q165只能在明确付费后的排序中使用，或作为不影响控制的离线诊断。

标签对应“执行候选前8动作，随后固定97”的延续结局，不是局部动作真值；也不能从低预算失败直接推断165能救回。源编译动作的标签不能转给新eager动作。budget ID、scene/seed、最终长度和抽样分位不得进入模型。

本轮建议报告三个直接指标：低候选Brier相对于该fold训练常数先验；同状态q165−q97的方向、绝对差及14个结局不同对的准确率；实际获取次数、232成本和后续plan净救回。原始pooled OOF AUC连同fold先验报告，不翻转分数，不把事后先验中心化当部署规则。

## 预存五折诊断，仅作后续预案

FOLDS_DIAGNOSTIC.json按来源scene库存和97结局预先固定15scene五折。正、负scene各按(task,整数scene,seed)升序排列，第i折取positive[i]、negative[i]、negative[i+5]。每折1成功scene、2失败scene，训练剩4成功/8失败；不使用v3预测、特征或高候选结局来分组。

**本轮不运行此诊断，不参与主筛查或候选选择。** 如果未来执行，应对所有参与对照使用同一划分，分别报告每fold和宏平均指标，以及fold常数先验，不能只报告pooled AUC。

|fold|留出成功scene|留出失败scene|测试低候选/成功|双候选训练先验|
|---|---|---|---:|---:|
|0|handover_block/21|click_alarmclock/0, hanging_mug/9|24/4|0.465368|
|1|handover_block/22|click_alarmclock/4, hanging_mug/20|9/4|0.465368|
|2|hanging_mug/0|handover_block/3, place_burger_fries/4|20/7|0.489177|
|3|hanging_mug/3|handover_block/20, put_bottles_dustbin/4|11/6|0.488095|
|4|hanging_mug/21|hanging_mug/8, stack_blocks_three/9|10/4|0.453463|

低候选全部74行（42配对低候选+32普通候选）在每fold都有正负标签。但旧42子集不保证每fold两类齐全，某些fold的低候选AUC应报告未定义，不能填0.5或跳过后只留有利fold。新增双候选监督使各scene成功比例不再是0/1，所以即使97分层平衡，双候选训练先验仍不完全相等；上表已显式计算，不能声称先验问题彻底消失。

五折诊断减少LOSO机械先验混淆，不能增加独立样本。所有15scene已用于开发；新策略仍需冻结后在新的scene上完整rollout确认。清单记录了来源CASES和场景身份源文件hash，未拟合模型或运行GPU。
