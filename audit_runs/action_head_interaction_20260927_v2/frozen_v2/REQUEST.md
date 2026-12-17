# FastWAM Action-DiT Head Information-Interaction Audit v2

## 0. 执行任务与研究目标

请在现有 FastWAM 仓库中实现并执行本实验，不要只返回计划。

先定位 v1 审计代码、108 个 frozen states、输入 manifest、保存的 noise 和 eager baseline，再完成数值门检、全量分析、独立复核和报告。

本轮研究每个 `(layer, head)` 的三层信息组织方式：

1. **来源分配**：action query 怎样在当前 video keys 与 action keys 之间分配 attention？
2. **来源内部连接**：在 video 内部读取哪些 token；在 action chunk 内部读取哪些 action positions？
3. **输出组合**：两类来源的加权 V，在 head 输出及输出投影之后，分别形成怎样的向量？

不预设 head 存在固定语义功能，不强制给全部 heads 分类。允许发现稳定模式、状态依赖模式，或没有可复现的新模式。

必须区分：
- Attention 权重和连接模式；
- 前向计算中的来源输出分量；
- 最终 action 的因果重要性。

前两项不能自动证明第三项。

### 本轮边界

- 不训练。
- 不重新运行环境或生成新 trajectories。
- 不新增消融、剪枝或 head 替换。
- 不做动态 N、previous-action prior 或控制策略。
- 不修改生产 compiled 推理图。
- 不覆盖 v1 的代码、数据和结果。
- 仅在独立 eager replay 中增加只读诊断，返回原 attention 输出。

沿用项目现有环境和已授权的作业提交方式；使用 uv 的项目继续使用 uv，不另建 conda 环境，不修改 Slurm/RoboTwin 配置。

本地路径请自行定位，不把旧报告中的相对路径视为已验证路径。缺少关键数据、权重或执行资源时，明确报告阻塞项，不伪造结果、不静默缩减协议。

---

## 1. 固定数据与运行配置

### 主审计

沿用 v1 的：
- 108 个 frozen states；
- 12 tasks、4 LIBERO suites、36 episodes；
- 每个 episode 的 first/middle/last planning state；
- 包含失败 episodes；
- 每个 state 原来保存的一份 initial action noise；
- H=32、N=10。

复用原 observation、instruction、proprio、noise、实际 sigma schedule 及所有其他推理输入。不要重新构造一个“看起来相同”的采样时间表。

### 运行时必须核实

- 30 layers × 24 heads = 720 个 `(layer, head)`。
- Head dimension 为 128。
- Action-DiT hidden dimension 预期 1024，attention projection width 预期 3072；二者不要求相同。
- 每个 head 有 32 个 action queries。
- Key/value 路由严格为 `[KV_video_current, KV_action]`。
- 预期 video keys=98，action keys=32。
- 当前 video 只有一帧。
- Camera 0=`image`，camera 1=`wrist_image`。
- 两个相机各对应一个 7×7 token 区域。

相机 token 索引必须从实际预处理、patch 排布和 flatten 顺序核实，不能直接假定前 49 个/后 49 个 token 分别属于两个相机。

Text/proprio cross-attention 不纳入分析，但其输入和计算保持原样。

所有 layer/head/action-position 编号使用 zero-based。

---

## 2. Observer：只观察，不改变原计算

在独立 eager replay 中，读取实际送入 attention 的 Q/K/V。

要求：
- Q/K 来自实际 normalization、RoPE 等处理之后。
- V 是原 attention 实际使用的 V。
- 使用实际 scale、mask、bias、token 顺序及 eval 状态。
- 不原地修改任何模型 tensor。
- 不改变采样依赖的随机数状态。
- 显式诊断只用于统计，返回值仍然是原 SDPA 输出。

每个 state、step、layer、head 的诊断矩阵：

```math
P = softmax(scale * QK^T + M)
  = [P_v | P_a]

P_v ∈ R^(32×98)
P_a ∈ R^(32×32)
```

`scale`、mask 及额外 bias 均以实际实现为准，不能凭论文示意图重建。

显式 attention 使用 FP32，聚合统计使用 FP64。记录实际诊断精度设置，诊断不能永久改变原推理的 backend/precision 配置。

逐 query 保存：

```math
m_v(i) = sum_j P_v(i,j)
m_a(i) = sum_j P_a(i,j)
```

两类 mass 分别求和，不能用 `1-m_v` 替代接近零的 `m_a`。

检查：
- 概率和；
- mask 是否生效；
- video/action partition；
- camera partition；
- 非有限值与异常维度。

---

## 3. 全部 720 个 heads 的描述符

### 3.1 来源分配

逐 state/step/layer/head/query 保存：

- `video_mass`
- `action_mass`
- 每类可见 token 的平均权重：`m_v/n_v`、`m_a/n_a`
- 实际可见 token 数量及 valid masks

`n_v,n_a` 根据实际 mask 逐 query 计算。

当 98+32 个 keys 全部可见时，均匀 logits 的 video mass 基准是：

```math
98 / (98 + 32) ≈ 0.754
```

这只是 token 数量基准，不是功能或重要性阈值。不能用 token-count 校正覆盖 raw mass。

来源内部的条件分布：

```math
Ptilde_v(i,j) = P_v(i,j) / m_v(i)
Ptilde_a(i,j) = P_a(i,j) / m_a(i)
```

这些条件分布只用于分析，不用于替换原计算或计算来源输出。

主分析要求对应来源 `mass > 1e-6`。
不满足时：
- 条件描述符置为缺失；
- 保存 valid mask；
- 不得置零参与平均。

另以 `1e-8` 和 `1e-4` 检查主要汇总结论的敏感性，报告有效覆盖率。它们是数值解释门限，不是 head 分类阈值。

### 3.2 Action 内部连接：本轮重点

对 `Ptilde_a` 至少计算：

| 指标 | 定义 |
|---|---|
| self mass | `Ptilde_a(i,i)` |
| near-neighbor mass | `1≤abs(j-i)≤2` 的质量，不含 self，边界不循环 |
| earlier-position mass | `j<i` 的质量 |
| later-position mass | `j>i` 的质量 |
| mean index distance | `sum_j Ptilde_a(i,j)*abs(j-i)/(H-1)` |
| conditional entropy | 按该 query 可见 action key 数量归一化；只有一个可见 key 时为 0 |
| incoming-column concentration | 对有效 query 行平均，得到列分布，再保存 top-1 mass、列熵、top-1 index |

保留逐 query 指标；incoming-column 指标单独标注为矩阵级统计，不把它重复成 32 份独立观测。

检查以下连接现象，但不预先把它们定义为互斥类别：
- 对角集中；
- 相邻位置集中；
- 多个 queries 共同读取少数列；
- 广泛读取 chunk 内多个位置；
- 其他可复现结构。

必须保存代表矩阵的数值，不能只保存 entropy 或图片。

跨状态比较“共同列”时，要检查列索引是否改变。列熵稳定不等于读取位置稳定。

Earlier/later 指预测 chunk 内的位置，不是真实历史/未来观测。不得把共同列直接命名为关键动作、规划锚点等语义功能。

### 3.3 Video 内部连接

保留 v1 的：
- Camera mass/fraction；
- Video conditional entropy、peak；
- Camera-local centers/dispersion。

新增：
- 保留 action-query 维度的 camera-local 7×7 maps；
- 完整 query×video-token 矩阵；
- 同一 head 不同 action positions 的 video 读取分布差异。

定义 `query-position diversity`：
- 使用来源 mass 有效的 query 行；
- 计算每行 video 条件分布与有效行平均分布之间的 Jensen–Shannon divergence；
- 取行平均，使用 base-2 logarithm；
- 有效行不足两行时标为无效；
- 同时报告有效覆盖率。

标准展示：
- Early queries：`[0:4]`
- Middle queries：`[14:18]`
- Late queries：`[28:32]`
- 完整 query×video-token 矩阵

分段仅用于展示，不替代逐位置统计。

RGB 叠图必须使用真实 resize/crop/patch 顺序。不要把 token 索引等同于物体标签或某相机独占的感受野。

本轮不新增语义标注或 segmentation pipeline。

---

## 4. 加权 V 与输出投影

必须使用原联合 softmax 的权重 P，而不是来源内归一化后的 Ptilde：

```math
Y_v = P_v V_v
Y_a = P_a V_a
Y = Y_v + Y_a
```

核实 head 拼接布局和输出线性层。

采用行向量记法，令该 head 的输出投影为：

```math
W_O^(h) ∈ R^(d_head×d_model)

C_v = Y_v W_O^(h)
C_a = Y_a W_O^(h)
```

要求：
- 核实权重存储方向、reshape 和 head 排列顺序；
- 输出 bias 只在完整输出重建时加一次；
- 不把 bias 分配给各 head 或来源；
- 存在额外非线性时，明确可做线性分解的位置；
- 不把穿过非线性的分解声称为精确分解。

逐 query 保存 Y 空间及投影后 C 空间的范数、来源方向关系和组合摘要。

投影后至少包括：

```math
video_norm = ||C_v||
action_norm = ||C_a||
combined_norm = ||C_v + C_a||

projected_video_norm_share
    = ||C_v|| / (||C_v|| + ||C_a||)

source_cosine
    = <C_v,C_a> / (||C_v|| * ||C_a||)

cancellation_ratio
    = ||C_v+C_a|| / (||C_v|| + ||C_a||)
```

`cancellation_ratio` 越小，表示两来源相加后的范数相对于分量范数和越小；不要只凭名字解释结果。

分母或分量范数接近零时，置为无效并保存覆盖率。门限写入 PROTOCOL 后冻结，不用加 epsilon 的方式制造可解释 cosine。

重点检查：
- `video_mass` 与 `projected_video_norm_share` 是否对应；
- 哪些 head/state/step/position 中二者明显分离；
- 两来源输出方向是否相近、正交或相反；
- 来源变化是否伴随输出组合变化。

这些是基线前向计算的直接来源分解：
- 不是消融结果；
- 不是最终 action 的贡献百分比；
- 不是因果重要性；
- 不证明固定语义功能。

Action V 可能已经包含之前注入的视觉/语言信息，因此“读取 action tokens”不等于读取纯动作信息。

---

## 5. 稳定性：分别检查三个层面

分别分析：
1. 来源配比；
2. 来源内部连接；
3. 输出组合摘要。

保留以下变化轴：
- Task；
- Episode；
- State；
- Denoising step；
- Action query position。

沿用 `task → episode → state → step` 的分层结构，action position 单独分析。

至少区分：
- Task means 的差异；
- Episode means 的差异；
- State means 的差异；
- State×step 的差异；
- 固定 state 内的 step variation；
- 同一 episode 内的 state variation；
- Query-position dependence。

不得用 task 平均值的稳定替代单状态稳定。

全头 intra/inter 统计：
- Between-head variance 先在各层内部计算；
- 再汇总 variance terms；
- 不改成跨层 head 混合比较；
- 不平均各层 ratio；
- Between variance 近零时明确标注，不用任意 epsilon 生成结论。

除总体结果外，保存 per-head、per-layer、per-task 结果。

对于代表 heads，除了摘要稳定性，还要比较实际连接矩阵：
- 分布变化；
- 热区/共同列索引是否改变；
- 不同 action positions 的读取是否改变。

不得把 entropy/mass 稳定写成整个连接矩阵不变。

本轮以描述统计为主。不得把 32 positions、10 steps、720 heads 当成独立 episode 样本来计算 IID p-values。

---

## 6. 固定发现集与验证集

### 划分

- Episode 0：发现集，用于新增代表 heads 的选择。
- Episodes 1–2：验证集，固定选择后再验证。
- 两组覆盖相同的 12 tasks，因此不是 held-out-task 泛化。

可以预先汇总全头描述符，但新增代表 head 选择程序只能读取发现集。

原来的六个 heads 全部保留：
- L17/H18
- L17/H14
- L6/H20
- L6/H11
- L29/H8
- L29/H11

### 新增代表 heads

额外最多选择三对，分别按以下指标，在发现集中寻找最大层内均值差：

1. Action `self + near-neighbor` conditional mass；
2. Action incoming-column top-1 mass；
3. `projected_video_norm_share - video_mass`。

候选要求：
- 前两项：至少 80% 的发现集 query records 满足 `action_mass≥0.05`；
- 第三项：至少 80% records 的 projected norm share 有效；
- 每对必须来自同一层；
- 均值按 state 等权，state 内对有效 step/position 等权；
- 矩阵级 incoming-column 指标按 state/step 汇总，不重复 query 计数；
- 并列时按 layer/head 索引固定排序选择。

保存：
- 候选资格和覆盖率；
- 各候选发现集数值；
- 最终选择；
- 排除原因；
- 固定规则。

不要求三组选择互异；重复只保留一份数据。

无合格候选时如实报告，不在验证集上放宽条件，不挑“验证表现最好”的替代 head。

在验证集报告相同指标、差异方向、状态/任务层面的保留情况及反例，不将探索性选择规则解释为显著性检验。

---

## 7. 小规模初始噪声对照

固定每个 task 的 episode 2 middle state，共 12 states。

对每个 state：
- 保留原 noise 的主审计结果；
- 增加 seeds `101,202,303` 的三份 action noise；
- 其他输入与 schedule 全部固定。

使用原项目的 noise 设备、dtype、shape 和生成约定。使用独立 generator，避免污染其他推理的 RNG 状态。

保存实际 noise tensor 和 hash，不能只保存 seed。

共新增：
- 12 states × 3 noises = 36 次完整采样；
- 每个 probe observation 共 4 份 noise。

检查来源配比、内部连接及输出组合摘要是否随 noise 改变。

这个对照只能描述所测 observations 的 noise sensitivity，不能彻底分解主审计中的 observation/noise 影响。

### 计算记账

主审计 108 次，加新增 noise 36 次，共 144 次完整采样。

N=10 时，预期为 1,440 次 Action-DiT forward。

另行记录：
- 缺失 eager reference 的补跑；
- 数值门检与重复；
- 代表矩阵补存的 replay；
- 独立复核 replay；
- 显式 attention/投影诊断的墙钟与显存开销。

不得把本轮描述分析写成加速结果或 NFE reduction。

---

## 8. 数值门检与独立复核

先选择覆盖四个 suites 的固定小批量完成门检，再扩大到全量。

### A. Observer 无扰动

每个主 replay 的最终 action，必须与同配置 plain eager reference 逐位一致。

优先使用 v1 已保存的 plain-eager action；缺失则补跑 hook-disabled reference 并单独记账。

新增 noise records 也需要各自的 plain-eager reference。

不能用 compiled action 替代 eager reference。

任何非零 observer drift 都先排查并修复，不得把受扰动结果混入正式结果。

### B. 显式诊断准确性

分别检查：

1. `Y_v + Y_a` 与同一显式 P 的完整 `PV`；
2. 所有 head 的投影分量之和与完整显式输出投影；
3. 完整输出 bias 仅加一次；
4. 显式 FP32 重建与实际 SDPA head 输出的误差。

前两项是分解/布局重建检查；第四项是实现数值差异。必须分开报告，不预设显式 FP32 与 SDPA 逐位相等。

门检中的阈值、dtype 和处理规则在全量运行前冻结。无法通过时报告具体误差与原因，不能为了通过而事后任意放宽。

### C. 保存真实张量供独立复算

按 manifest 固定选择每个 suite 的一个 state，保存 steps `0/5/9`：

- 原来的六个 heads；
- 用固定随机种子抽取的另外六个 heads；
- 抽样规则和种子写入 PROTOCOL。

保存实际：
- Post-normalization/post-RoPE Q/K；
- V；
- Mask/bias/scale；
- 原 SDPA head 输出；
- 对应输出投影；
- Dtype、shape、head layout 与 token 索引元数据。

用独立脚本 FP64 重算概率、来源分解和关键描述符，不仅调用同一个 observer 函数再次输出相同统计。

同时校验输入/输出 hash、覆盖率、shape、分区和选择规则。

V1 eager/compiled discrepancy 只作为实现差异背景，不作为统计显著性阈值，不修改 production compiled 路径。

---

## 9. 存储与执行顺序

新增独立目录，例如：

```text
frozen_v2/
results_v2/
```

具体命名遵循项目约定，不覆盖 v1。

### 执行顺序

1. 定位并核实 v1 代码、数据、权重、输入和 eager references。
2. 冻结 PROTOCOL、manifest、统计定义和选择规则。
3. 实现 observer、描述符、输出分解及测试。
4. 完成四套件数值门检。
5. 执行 episode 0，固定新增代表 heads。
6. 执行 episodes 1–2，并补齐代表矩阵。
7. 执行 36 次新增 noise 采样及 eager controls。
8. 独立复算、生成图表和报告。

符合最终固定协议的门检 records 可复用，避免无意义重复。

### 存储要求

- 按 state 流式处理。
- 全部 720 heads 保存逐 step/position 核心描述符和 valid masks。
- 保存矩阵级统计时明确维度，不伪造 query 维度样本。
- 代表 heads 保存可重画图的数值矩阵，不只保存 PNG。
- 原始验证 Q/K/V 单独保存。
- 不将全量高维 projected vectors 常驻 GPU/内存。
- 开跑前估算磁盘、内存、显存和墙钟需求。
- 发现阶段保留足够数据，以便选出代表 heads 后复核；需要补跑时单独记账。

遇到存储限制，优先采用分块/压缩/流式写出，不静默减少 states、steps 或 heads。

---

## 10. 必须交付

至少包括：

```text
results_v2/
├── PROTOCOL.md
├── manifest.json
├── selection.json
├── per_state_descriptors/
├── representative_matrices/
├── verification_tensors/
├── stability_summary.*
├── noise_probe.*
├── numerical_controls.*
├── INDEPENDENT_REVIEW.json
├── figures/
└── REPORT.md
```

同时交付：
- 可执行的采集、分析、复核脚本；
- 实际运行命令；
- 代码版本与权重/输入 hash；
- 日志和实际计算开销；
- 测试结果；
- 失败、缺失和跳过项。

报告展示三组主图：

1. **来源分配与输出组合**
   - Video/action mass 随 step、position 的变化；
   - Raw video mass 与 projected video norm share；
   - 来源方向关系和 cancellation ratio。

2. **来源内部连接**
   - Action→action 完整 heatmaps；
   - 保留 action-query 位置的视频读取矩阵；
   - 正确对齐 RGB 的 camera-local maps；
   - 不只展示跨状态平均图。

3. **稳定与变化**
   - 发现/验证结果；
   - 跨 task/state/step/position 的变化；
   - 固定 observation 多 noise 对照；
   - 展示反例，不只挑最清晰的 heads。

图中索引全部 zero-based。

不得给没有语义标注和对应因果检验的模式冠以“夹爪头”“物体头”“接触头”等名称。

---

## 11. 报告要回答的问题与完成标准

报告必须回答：

1. 哪些 heads 的 video/action 来源配比稳定，哪些随状态、位置或 noise 改变？
2. 低 video-mass heads 在 action 内部主要读取自己、邻域、共同列，还是其他结构？
3. 同一个 head 的不同 action queries 是否读取不同 video tokens？
4. 上述内部连接现象能否在验证 episodes 保持？有哪些反例？
5. Attention mass 与投影后向量分配什么时候一致，什么时候分离？
6. Video/action 来源输出是否存在明显方向差异或抵消？
7. 当前支持哪些描述性结论，不支持哪些语义、因果或生产推理结论？

完成条件是：
- 协议落实；
- 全量覆盖；
- Observer 无扰动；
- 显式分解通过复核；
- 结果可从保存数据重建；
- 报告及限制完整。

发现稳定新模式不是完成条件。没有发现也如实报告，不为获得分类或正面结果调整规则。

请开始执行，完成后返回实际结果摘要、数值控制结果、关键图表和产物路径；不要仅返回一份新的实验计划。