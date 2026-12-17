# FastWAM Head-aware Acceleration Feasibility Audit v3

## 0. 任务与研究问题

在当前已经跑通的 FastWAM 仓库中实现并执行实验，不迁移 EasyWAM，不更换 checkpoint，不重新训练。

研究问题：

> 能否利用不同 Action-DiT heads 的信息读取差异，减少 attention 计算，并且比同预算的随机分配或统一分配更好地保持动作输出？

本轮不是：
- 继续寻找 head 的语义功能；
- 训练一个 head 分类器；
- 证明 attention 权重等于因果重要性；
- 修改 denoising N、sigma schedule、action horizon 或执行长度；
- 做 previous-action prior、跨状态缓存；
- 立即开展大规模闭环评测。

本轮包括：
1. 生产推理成本 profiling；
2. 最小读取范围近似实验；
3. Head-aware 与同预算对照；
4. 有条件地实现真实减少计算的原型；
5. 输出动作误差—延迟结果及后续决策。

负结果同样是有效结果。不得为得到加速而更换成较慢 baseline。

---

## 1. 固定代码、数据和执行边界

### 代码与环境

沿用当前 FastWAM 仓库、现有 checkpoint 和项目环境。

- 使用现有 uv 环境管理约定。
- 不覆盖 v1/v2 代码、数据、报告。
- 新建独立 `frozen_v3/`、`results_v3/` 或项目约定的等价目录。
- 固定代码 commit、模型权重 hash、运行配置和依赖版本。
- 不修改 Slurm/RoboTwin 配置，不自行扩大资源申请。
- 使用已有授权的运行方式。

### 主数据

定位并复用 v2 对应的 108 个 frozen states：

- 12 tasks，4 LIBERO suites；
- 36 episodes；
- 每个 episode 的 first/middle/last planning state；
- 保留失败 episodes；
- 使用原保存的 observation、instruction、proprio 和 initial noise。

沿用：
- H=32；
- N=10；
- 原实际 sigma schedule；
- 原 action normalization、gripper 映射及模型后处理。

实际执行 action 数量 E 从当前评测配置核实，不假定为 10 或 16。

### 路由核实

预期：
- 30 layers × 24 heads；
- 32 action queries；
- `[98 current-video keys, 32 action keys]`；
- 每个 head dimension=128。

必须以运行时路由为准。若与 v2 不一致，先报告原因，不静默套用旧索引。

本轮只近似 Action-DiT 的这条 mixed self-attention。
Video-DiT、text/proprio cross-attention、MLP、scheduler 等保持不变。

### 已知统计边界

本轮选择规则不使用尚需核查定义的 `video_query_js`，也不依赖 noise 图中的极值解释。

不修改旧报告来配合新实验。

---

## 2. Gate A：先测生产推理的计算成本

### 2.1 固定 profiling 子集

每个 task 取 episode 0 的 middle planning state，共 12 states。

使用没有 observer 的原始生产推理路径：
- Batch size=1；
- 原生产 dtype、backend 和 compile 设置；
- 固定 noise；
- 不改变输入处理或缓存策略来偏袒某个方法。

先完成编译和充分 warm-up，再计时。
建议至少 10 次 warm-up，并确认之后没有重新编译。

每个 state 至少测 3 次，共至少 36 次计时。
报告 median、P90、逐 state 结果。

### 2.2 分开测两类时间

A. 实际 policy inference latency：
从已有 policy 接口接收输入，到返回后处理 action。
不含 simulator step、网络传输和作业排队。

B. Action denoising latency：
只测固定条件已准备好之后的 N=10 动作采样。

不能把预计算后的 denoising 时间冒充完整 policy 时间。

### 2.3 成本分解

另做带 profiler 的诊断运行，尽可能分解：

- Observation preprocessing / transfer；
- VAE / video condition encoding；
- Video-DiT；
- Action Q/K/V projection；
- Action mixed attention：QK、softmax、PV；
- Attention output projection；
- Text/proprio cross-attention；
- MLP；
- Scheduler / action output / postprocessing；
- 其他调度与数据搬运。

使用不重叠的统计口径，不能把父子 scope 重复相加。
Profiler 运行只用于归因，正式延迟来自关闭 profiler 的运行。

GPU 异步执行必须正确同步。
记录 compile、autotune、缓存冷热和 backend。

### 2.4 估算本轮方案的乐观上限

本轮读取范围缩减原型首先只减少 mixed-attention 运算，
不默认省掉 QKV projection、输出 projection 或 MLP。

设这部分可被省去的耗时占总延迟比例为 f，
报告乐观上限：

```math
ideal_speedup <= 1 / (1 - f)
```

这只是成本筛查，不是实测加速预测。

工程筛查门限：
若即便将目标 attention 成本全部消除，
完整 policy 加速上限仍低于 1.05×，
则不开展大规模 kernel 开发。

此时仍可完成下一节最小近似实验，交付负面的应用可行性结果。
1.05× 是本轮投入决策门限，不是普适科学阈值。

---

## 3. Gate B：先做三个固定 head 的最小近似实验

先在上述 12 个 states 上测试，不立即扩展到全部 heads。

### 3.1 三种候选干预

| Head | 近似 |
|---|---|
| L28/H8 | Action-only：删除该 head 的 video keys，保留全部 action keys |
| L17/H14 | Video-only：保留全部 video keys，删除该 head 的 action keys |
| L29/H23 | Video + local action：保留全部 video keys，action keys 只保留自身及前后两个位置 |

三种近似分别独立测试：
- 每次只修改一个指定 head；
- 在全部 10 个 denoising steps 使用相同规则；
- 其他 heads 完全保留原计算；
- 不把三种干预先叠加再解释。

这是候选机制测试，不代表这些 heads 已被证明可安全近似。

### 3.2 正确定义近似

近似在实际 normalization/RoPE 后的 Q/K/V 上实施。

删除连接后，在剩余可见 keys 上重新做同一次 softmax。
不得把 video 和 action 分别归一化，再直接相加。

始终与原 mask 取交集，不允许打开原本不可见的连接。

Local action 对 query i 的保留集合为：

```math
{j : |j-i| <= 2}
```

边界不循环，不填入额外动作位置。

保留完整 QKV 投影和原输出投影。
不要假设归一化按 head 独立，提前裁掉投影维度。

### 3.3 数值对照

至少保留：

1. 原始 eager baseline；
2. 原始 production baseline；
3. 干预 wrapper 的 identity/sham 模式；
4. 真实近似。

Identity 模式不改变连接，返回原计算。

如果实现按 head 分组调用 attention，额外测：
“相同 head 分组，但所有 keys 都保留”的 full-group control。

分别报告：
- Observer/wrapper drift；
- 分组/backend 带来的数值变化；
- 真正删除连接后的变化；
- Eager/production 差异。

不能用 eager/compiled discrepancy 当作随机噪声阈值，
也不能用“sham 为零”声称删除 keys 的所有数值混杂都已消除。

---

## 4. Gate C：冻结一个无需训练的 head-aware 规则

若 Gate B 没有实现或数值问题，则扩展到全头候选。

### 4.1 数据划分

- Episode 0：规则构建和分类；
- Episodes 1–2：固定规则后的确认评估。

注意：episodes 1–2 已在 v2 中查看过。
本轮应称其为“固定规则后的确认集”或“复用的 episode holdout”，
不能声称它是从未看过的全新测试集。

后续强泛化结论需要新增未用于分析的 episodes/tasks。

### 4.2 候选计算方式

每个 `(layer, head)` 可以选择：

- FULL：全部 video + action；
- ACTION_ONLY；
- VIDEO_ONLY；
- VIDEO_PLUS_LOCAL_ACTION，窗口半径固定为 2。

本轮不增加更多窗口、token clustering 或动态刷新策略。

### 4.3 分类依据

仅使用 episode 0 中保存的原联合 attention P。

对于候选读取规则 r，计算逐 state/step/query 的被删除概率质量：

```math
deleted_mass_r(i)
    = sum_{j not in retained_keys_r(i)} P(i,j)
```

每个 head 的风险代理为上述值的 P99。

固定三档门限：

```text
tau = 0.001, 0.01, 0.05
```

对于每档 tau：
- 只接受 `P99(deleted_mass) <= tau` 的候选读取方式；
- 从合格候选中选择保留连接最少的方式；
- 没有合格近似则 FULL；
- 并列时使用预先固定的排序；
- 保存每个 head 的风险代理、保留连接数和最终类别。

这是无需训练的静态规则。
不得根据确认集 action error 修改类别、门限或窗口。

P99 deleted mass 只是选择代理，不是误差保证。
必须保留最终动作评估。

### 4.4 部署时不重新计算完整 attention 来分类

Head 类别在离线发现集上冻结。
真实推理只查预先保存的分类表。

不能在运行时先算完整 QK/P 来选择 keys，再把这部分计算排除出耗时。
离线分析成本也要单独报告。

这属于模型相关的离线配置，
不是尚未验证的 training-free 跨模型通用规律。

---

## 5. 同预算对照：检验 head 分类是否真的有价值

对每档非空 head-aware 设置，至少比较：

### A. FULL

原始完整模型。

### B. HEAD_AWARE

按上一节冻结的 head 类别执行。

### C. RANDOM_ASSIGNMENT

在每一层内部随机打乱 head 类别，保持该层：
- 各类 head 数量；
- 每种读取规则；
- 每个 query 的总保留连接数。

使用固定 seeds：3407、3408、3409。
在运行确认集之前保存随机映射。

这检验：
“把同样的计算方式分配给正确的 heads”是否有作用。

### D. UNIFORM_BUDGET

不使用 head 的 attention 统计。

对每个 layer/query：
- 取 HEAD_AWARE 的总保留连接数；
- 尽可能均分给该层 heads，每个 head 的数量最多相差 1；
- 每个 head 保留自身 action key；
- 其余从原可见 keys 中按固定等间距规则选择；
- 余数按固定 head 编号分配；
- 选择算法在观察确认集结果之前冻结。

检查实际总连接数是否与 HEAD_AWARE 一致。
无法完全对齐时报告差值，不假称严格同预算。

### 对照解释边界

相同连接数只代表 attention 连接预算相近，
不保证 GPU 延迟相同。

分组、gather、mask、kernel launch 和缓存读写可能不同，
必须分别报告真实耗时。

不能因随机策略误差更大，就自动声称已经实现生产加速。

---

## 6. Frozen-state 动作误差

对最终进入 Gate C 的设置，在 108 个 states 上完整运行 N=10 采样。

每种方法：
- 使用相同初始 noise；
- 固定所有非近似配置；
- 保存完整预测 action；
- 记录实际执行的 head 配置；
- 记录异常和失败，不静默跳过。

相对于对应数值路径的 FULL，至少报告：

1. H32 normalized action RMSE；
2. First-4 RMSE；
3. First-E RMSE，E 从实际评测配置读取；
4. 每个 action channel 的误差；
5. Max absolute difference 及对应 state/position/channel；
6. 按原后处理规则得到的 gripper command 是否改变；
7. 每个 task 的结果；
8. Median、P90、P95、maximum，而不只平均值。

不要自行假设 gripper 二值阈值，复用项目的真实映射。

FULL 本身不是动作 ground truth。
这里测的是近似保真度，不是任务正确率。

任何 RMSE 门限都不能未经闭环检验解释为“安全”。

重点比较：
- 相同预算下，HEAD_AWARE 是否优于 RANDOM/UNIFORM；
- 优势是否跨 task 保持；
- 是否存在局部较大的 gripper 或动作前缀变化；
- 收益是否仅存在于平均值，而尾部误差明显恶化。

---

## 7. Gate D：有希望时才实现真实省计算的原型

必须同时满足：
- Gate A 显示目标算子有可用的时间空间；
- Gate C 显示至少一档 head-aware 设置具有值得保留的误差—预算表现。

先按发现集结果选一个配置用于优化，不反复在确认集上调类别。

### 实现要求

- 按 layer 和读取类型合并 heads，避免每个 head 单独启动 kernel；
- ACTION_ONLY/VIDEO_ONLY 尽可能物理缩小 K/V 序列；
- LOCAL 方案若仍执行完整密集矩阵，只能标作正确性模拟；
- 保持原输出拼接顺序、输出投影、残差和 gating；
- 不更改权重；
- FULL fallback 必须可用。

只加 dense mask 的实现不能声称减少了 FLOPs 或产生真实加速。

无法得到有效 kernel 原型时：
报告“近似有效但当前实现未加速”，不要隐藏成本。

### 延迟比较

关闭 observer、统计 hooks、profiler 和磁盘写出。

以同硬件、batch size=1、相同输入和充分 warm-up 比较：
- 原生产 FULL；
- 新实现 FULL/identity；
- HEAD_AWARE；
- 能实现等价高效执行的对照。

正式计时不得拿 eager diagnostic 与 compiled approximate 比较。

记录：
- Policy latency；
- Action denoising latency；
- Mixed-attention latency；
- Kernel 数量；
- Peak memory；
- 新增 gather/scatter/调度开销；
- Median/P90；
- 编译或重新编译情况。

原生产 FULL 才是实际加速基线。
新实现 FULL 仅用于定位实现开销。

---

## 8. 存储、测试与报告

至少交付：

```text
results_v3/
├── PROTOCOL.md
├── manifest.json
├── baseline_profile/
├── pilot_interventions/
├── head_assignments/
├── matched_controls/
├── per_state_actions/
├── action_error_metrics.*
├── latency_metrics.*
├── numerical_controls.*
├── TEST_RESULTS.*
└── REPORT.md
```

测试至少覆盖：
- Token 分区与 mask；
- Local 窗口边界；
- Head reshape/拼接顺序；
- 不同规则的保留连接数；
- Random/Uniform budget matching；
- Identity 模式；
- 未修改其他 attention 路径；
- Noise/RNG 一致性；
- 分类器只能读取发现集；
- 三档门限和规则的可复现性。

保存实际命令、代码差异、配置、hash、日志和失败记录。
环境或资源阻塞时明确报告，不用虚构结果填报告。

---

## 9. 本轮决策

报告最后必须分别回答：

1. 目标 attention 占实际推理时间多少？
2. 根据 head 模式选择近似，是否优于同预算随机/统一策略？
3. 优势是否体现在动作前缀和误差尾部，而不仅是均值？
4. 原型是否真正降低原生产 baseline 的延迟？
5. 收益来自哪些算子，是否被额外调度开销抵消？
6. 是否值得进入完整 LIBERO 闭环评测？

允许以下结论：

- 分类具有近似保真度优势，并且产生真实加速；
- 分类有优势，但没有实际延迟收益；
- 统一策略已经足够，head 分类没有额外价值；
- Attention 不是值得优化的主要成本；
- 当前读取范围近似破坏动作，不适合继续。

本轮不宣称保持任务成功率，因为没有执行闭环验证。

先完成 Gate A，再按结果推进。
不要跳过成本测量直接开发复杂 kernel；
不要为了得到正面结果不断扩展近似规则或调整验证集配置。