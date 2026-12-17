# 普通固定97候选补充数据审计

由 build_supplement.py 生成；只读已有记录，没有新GPU推理或rollout。

可用完整输入库存共 16 个场景、1365 个plan，其中成功 5 个场景、187 个plan。plan不是独立场景。

只在handover_block和hanging_mug中按任务平衡成功/失败场景；各桶按canonical scene ID升序选取，较多桶截断到较少桶数量。每条轨迹固定抽取 p=floor(f×(replans−1))，f∈{0,0.25,0.5,0.75}。只按场景结局分层，不按特征、评分或候选结果挑plan。

选中 10 个场景（成功5、失败5），预定40个候选。去除8个与旧42对或补充内部精确重复的输入+动作后，保留32个候选（成功15、失败17）。去重后不补抽替代位置。

与旧成对数据重叠5个场景组；合并后共15个场景组、116个来源动作候选。按group划分时，旧/新数据同场景必须一起留出。

|任务/场景|seed|结局|plan数|后端|选中|保留候选|
|---|---:|---|---:|---|---|---:|
|click_alarmclock/0|4300000|失败|50|compiled_actionloop_prefillgraph|否|0|
|click_alarmclock/4|4300005|失败|50|compiled_actionloop_prefillgraph|否|0|
|handover_block/3|4300003|失败|100|compiled_actionloop_prefillgraph|是|3|
|hanging_mug/8|4300013|失败|113|compiled_actionloop_prefillgraph|是|3|
|hanging_mug/9|4300014|失败|113|compiled_actionloop_prefillgraph|是|3|
|hanging_mug/0|4300002|成功|40|compiled_actionloop_prefillgraph|是|2|
|hanging_mug/3|4300008|成功|43|compiled_actionloop_prefillgraph|是|1|
|place_burger_fries/4|4300004|失败|63|compiled_actionloop_prefillgraph|否|0|
|put_bottles_dustbin/4|4300005|失败|213|compiled_actionloop_prefillgraph|否|0|
|stack_blocks_three/9|4300009|失败|150|compiled_actionloop_prefillgraph|否|0|
|handover_block/20|7300000|失败|100|eager_shared_first30|是|4|
|handover_block/21|7300001|成功|34|eager_shared_first30|是|4|
|handover_block/22|7300002|成功|32|eager_shared_first30|是|4|
|hanging_mug/20|7300001|失败|113|eager_shared_first30|是|4|
|hanging_mug/21|7300002|成功|38|eager_shared_first30|是|4|
|hanging_mug/22|7300003|失败|113|eager_shared_first30|否|0|

检查了来源manifest和冻结代码hash、每plan实际与名义预算97、相同mask、无额外计算、warmup通过、输入NPZ与记录中的图像/动作/proprio hash和动作数组一致。选中候选执行前8步且之后保持固定97；标签只属于该来源动作。所有读取的元数据和候选/前一plan输入均列在source_files中。

source_backend和source_runtime保留compiled ActionLoop/PrefillGraph与eager分支的实际运行说明、GPU、torch/cuda和来源hash。后续重放特征可以单独保存，但新生成动作不得自动沿用来源动作的标签。

canonical_scene_identity同时保存task、scene、seed和pair hash；group保留旧数据task/scene格式，并检查重叠group确实对应相同seed和pair。state_id使用与旧42对相同的观测/动作前缀摘要算法，因此相同plan索引但不同历史不会被错误合并。

监督是执行当前候选、后续固定97直到成功/步数上限的最终结果，包含后续执行影响。训练平衡不代表部署成功率；0.5阈值不能直接解释为已校准概率。

抽样比例依赖最终轨迹长度，仅用于离线抽样，禁止将抽样比例、最终steps/replans、结局、场景ID/seed作为在线预测输入。plan index如用于阶段特征应单独预声明。

本轮实际选中5个此前cluster验证场景，这5个场景转为开发数据；第6个hanging_mug/22因场景平衡未采样，但它的验证结局早已看过，也不能充当未见测试。未来完整rollout验证另留新场景。旧120场景缺少精确输入/动作数组，没有纳入。

去重明细见SUPPLEMENT_CASES.json的excluded_candidates；未选择场景仍完整列于inventory。
