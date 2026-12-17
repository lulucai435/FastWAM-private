# 机器人内部信号与选择性升级：定向文献核验

核验日期：2026-11-15。范围是“当前 plan 是否值得由 ACS97 升到 ACS165”，不是一般失败检测。只查原论文、作者项目页与官方仓库；没有改模型、启动 GPU 或复现论文数值。下列论文的性能数字只属于各自原实验。

最值得立即借鉴的是 **SAFE 的低开销 hidden-state probe**；与我们整体控制问题最接近的是 **AEGIS 的选择性升级**。但它们仍未替我们解决“同一个 FastWAM 从97加到165，是否产生正收益”：SAFE预测失败，AEGIS换成另一个更强模型。我们的监督目标需要继续使用同状态预算干预产生的救回／伤害标签。

|优先级|工作|直接贡献给本项目的东西|不能从原论文推出的结论|
|---|---|---|---|
|1|SAFE，NeurIPS 2025|已有隐藏状态 + 很小的监督 probe，避免全层注意力统计读出|失败概率高就应该加预算|
|2|AEGIS，2026预印本|选择性升级、保持若干chunk、降级滞回；同时统计救回与破坏|不同模型的升级收益可以迁移为97→165收益|
|3|FIPER，NeurIPS 2025|观察异常与动作不确定性应联合解释；短窗而非整条轨迹平均|高动作熵可以通过更多同模型计算消除|
|4|Sentinel/STAC，CoRL 2024|时序重叠应对齐；一致但不推进也是独立失败类型|简单动作差分等于原始分布STAC，也不等于预算价值|
|5|FAIL-Detect，RSS 2025|学习低维信号优于任意手工聚类的经验；成功分布可用于辅助|OOD状态一定可被高预算救回|

1. **SAFE: Multitask Failure Detection for Vision-Language-Action Models**

   直接读取 VLA 最后一层在 token logits 或 velocity projection 之前的隐藏向量，用1–2层 MLP/LSTM预测失败。对 π0 的特征张量为 horizon × flow steps × hidden dimension，分别消融 First/Last/Mean/First&Last 聚合。使用最终轨迹成败训练，在未见任务上评估。论文给出 SAFE-LSTM 2.3M 参数、0.73ms额外推理，对照 π0 为149ms；这是其硬件和实现中的数值。[论文方法、附录B.1、B.2及§6.4](https://arxiv.org/html/2506.09937v2)，[官方项目](https://vla-safe.github.io/)，[官方实现](https://github.com/vla-safe/SAFE)。

   **迁移建议（我们的推断）**：在必需的首30个 action block 结束时，读取最后层、velocity head之前的 action hidden，GPU上对前8个动作token做mean-pool，并比较全32token pooling。用很小的正则化线性probe起步。这个hidden已融合世界条件，不必再为信号重算30层 QK softmax、复制全部注意力图到CPU。可以额外对原生video prefill的末层表征做pooling，但先比较action-only与world+action的增量。读取首denoising step是我们为预算决策设置的因果约束，不能借SAFE对多种聚合的实验声称首步已经有效。

   **最小实验**：回放已有成对干预状态，仅执行共同首步并保存2–3种固定pooling，不扫描几十个层／头。比较“救回、伤害、双方成功、双方失败”标签的scene-held-out排序；预算阈值只在训练折选。原先保存的注意力统计不等于raw hidden，需确认可用缓存，缺失时一次prefix回放即可。首个测试目标是区分rescue与harm/tie，不能只复现最终失败AUC。

2. **AEGIS: A Backup Reflex for Physical AI — Calling a Stronger Policy Before Long-Horizon Failures Compound**

   读取SmolVLA action expert第15层 self-attention output projection，10个action token均值化为720维；用轨迹前30%的状态对最终失败标签训练，按轨迹70/15/15切分。超过阈值后在chunk边界切至独立强策略，并保持至少3个chunk、以滞回降级。论文报告LIBERO-Spatial每臂700条、救回65/646个弱策略失败（10.1%），随机触发为5.1%，强策略约占38%执行步。[原论文](https://arxiv.org/html/2606.06660v1)。

   **发布实现核验**：官方 `gate_config.json` 指向 `model.vlm_with_expert.lm_expert.layers[15].self_attn.o_proj`，并声明发布的probe为标准化logistic regression；这与论文§3.1及图5写的720→256→1 MLP不一致。模型卡/配置确有约10KB probe artifact、保持3chunks、20%早期禁用、滞回与触发次数cap。应按实际artifact解释，不能当作描述完全一致、已被我们复现的模块。[官方配置](https://huggingface.co/Kaikaku/aegis/blob/main/gate_config.json)，[发布文件](https://huggingface.co/Kaikaku/aegis/tree/main)，[作者模型卡](https://huggingface.co/Kaikaku/aegis)。

   **迁移建议（我们的推断）**：它最有用的是证明“轻量内部probe→有时调用更强执行器→实际救回”这一框架已有相近工作，以及升级可能需要持续几个plan。我们可固定比较升1次和升2–3次，并与相同持续长度／实际高预算量的随机窗口比较。不能原样照搬20%禁止期：我们的正例可能就在第2个plan；不能照搬38%比例。论文升级450M→4.14B独立策略，改变了模型能力；我们的97→165只是同一模型的计算近似，必须另证。训练标签仍是失败风险，没有直接学习升级收益。在线预算cap必须只用当前及过去分数，不能按完整未来轨迹排名。

3. **Failure Prediction at Runtime for Generative Robot Policies（FIPER）**

   同时计算policy observation embedding上的RND异常分数与Action-Chunk Entropy（ACE）；对短窗聚合，两个条件均超过成功rollout校准阈值才报警。ACE面向多模态动作分布，指出动作方差／时序分歧可以来自合理模式选择。其实验action batch为30、32或256；因此“读出分数轻量”不代表单次FastWAM采样即可取得。论文也明确讨论ACE计算负担。[论文§4、表5及B.6](https://arxiv.org/html/2510.09459v2)，[官方项目](https://tum-lsy.github.io/fiper_website/)，[官方代码](https://github.com/learnsyslab/fiper)。

   **最小实验（我们的推断）**：先用已有数据检验“世界表征变化 + action隐状态异常”的二维交互或小probe，在相同预算干预标签下是否优于各自单独项。借鉴联合解释和短窗，不直接上线30–256次采样。没有多个样本时，不能把单条轨迹的时间变化称为ACE或policy entropy。需要特别区分“模型不知道怎么做”和“ACS复用引入的误差”：前者升165也可能无效。

4. **Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress（Sentinel/STAC）**

   将不稳定动作与一致但不推进分成两类；STAC比较相邻chunk重叠部分的动作分布，用MMD或KDE近似分布距离；进度失败另用VLM。原实验STAC批量为32或256，不等于两个单样本之间的L2。作者还讨论排除二值gripper、缩短比较horizon以降低噪声。[论文§4.1及附录A.1](https://arxiv.org/html/2410.04640v2)，[官方项目](https://sites.google.com/stanford.edu/sentinel)，[官方代码](https://github.com/agiachris/sentinel)。

   **对现有实验的含义（我们的推断）**：我们已测的旧计划第9–16个动作与新计划前8个动作差异，是廉价单样本时序一致性基线；它失败并不等于完整STAC失败，但不值得为FastWAM在线复制32–256个样本。更有价值的是将同状态干预案例按“动作摇摆／接触后偏离／稳定停滞”分组，检查哪些失败类型确实能被预算修复。这个分组可帮助定向采集标签，不应直接把每类都设为高预算。

5. **Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies（FAIL-Detect）**

   用成功数据学习观测／动作分布，再以序列conformal阈值检测异常。其logpZO把观察embedding与proprio经flow映射到噪声空间，以噪声范数打分；RND是另一个有效学习型分数。作者报告学习型分数通常比PCA-kmeans等手工分数可靠；logpZO在A6000上约33–40ms/时刻，仍不是我们预算下可忽略的开销。[论文§IV、VI及附录A](https://arxiv.org/html/2503.08558v2)，[官方项目](https://cxu-tri.github.io/FAIL-Detect-Website/)，[官方代码](https://github.com/CXU-TRI/FAIL-Detect)。

   **迁移优先级较低（我们的推断）**：可以把成功分布距离／小RND作为同一pooled hidden上的便宜辅助基线；暂不为信号再训练和积分独立flow。它解决的是风险和OOD，观察越陌生不代表加68个block越有用。

建议只立刻开展一个新信号族：**共同首步的融合hidden → 低维pooling → 正则化线性／小MLP预算收益probe**。这与已失败的681维手工QKV统计聚类有实质区别：保留语义表征、用有监督的干预标签、读出更短。先用相同状态与相同历史预算的成对干预训练；历史策略不同的状态不能作为同一状态的反事实。测试分组必须按scene/rollout，不能随机拆plan。

最重要的目标变量可以写成 `Δ = S(当前165，后续97) − S(当前97，后续97)`，并为连续窗口单独定义标签。它是本项目的实验定义，不是上述失败检测论文已经验证的公式。优先验证这个低成本probe能否把救回排在伤害和无收益前面，再进入闭环。仅有最终失败分类AUC、世界特征聚类分离或更高不确定性，都不足以回答当前加算是否有用。
