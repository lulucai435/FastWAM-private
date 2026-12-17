本文件记录下一轮世界信号设计，状态为“待本轮 branch42 结果完成后决定是否执行”。本次只写文档，不运行 GPU，不排新任务，不修改任何冻结探针或协议。三个方向均为开发探索；现有标签已经参与选例和设计，不能把之后的分析称为盲测或独立验证。

**执行源码证据与边界**

本轮 [worker.sh](/data/code/FastWAM/audit_runs/rescue_signal_branch_probe_20261113_v1/worker.sh:25) 将 `action_residual_acs_20261019_v1` 及其 `source/src` 放入 `PYTHONPATH`；[model_io.load_model](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/model_io.py:12) 从该审计目录的 `source/configs` 实例化 `robotwin_uncond_3cam_384_release_1e-4`。以下优先引用这个实际运行路径。这里通过 worker、loader 和源码确认静态加载链，未另启模型进程；下一次 collection 的 runtime receipt 应同时记录 `type(model).__module__` 及对应模块 `__file__`，便于核对。

此前读过的 `inference_breakdown_20261015_v1/source` 不是自动生效的执行证据。本次已经逐字节 SHA-256 比对，以下四个文件与实际 `action_residual_acs_20261019_v1/source` 完全相同：

| 相对 source 的文件 | 实际执行路径文件 SHA-256 |
|---|---|
| `src/fastwam/models/wan22/fastwam.py` | `f37240c06104ca72c2e67ce1dcdac79b9421a60dba6ed7f191a10a51b59ccf02` |
| `src/fastwam/models/wan22/mot.py` | `e5de8a85fc8e42260f7adafa212b7efc33381e9c90a54918c7bb3d0fe906028b` |
| `src/fastwam/models/wan22/wan_video_dit.py` | `578712e83fac2815d3e3a3fd9134178028082deba361433122fe3c5764982dd6` |
| `configs/model/fastwam.yaml` | `0c9378106366d35f99ea3a82ef30afdfbab9a1d330af3e6de6c94c4490d24868` |

必须区分“当前视觉编码”与“预测的未来世界”：

- [实际模型配置](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/configs/model/fastwam.yaml:31) 为 `video_attention_mask_mode=first_frame_causal`、`action_conditioned=false`。
- [FastWAM.infer_action](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/fastwam.py:1117) 默认 `video_latents=first_frame_latents`；视频 timestep 为零，`video_expert.prepare` 接收 `action=None`，随后仅 prefill 当前观测的 K/V。
- [FastWAM._build_mot_attention_mask](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/fastwam.py:397) 允许动作读当前帧和动作 token，视频 query 不读动作 token。当前分支动作变化不会反向更新这份视觉编码。
- 同一 `infer_action` 对 `future_video_noise` 的注释明确写着未来槽为 sigma=1 噪声，**不是去噪后的未来观测**。本轮默认输入也没有请求此项。

因此不能把当前 K/V、上一时刻 K/V 差或 noisy future-KV 命名为“下一帧预测误差”。真正的预测误差需要先得到额外视频预测，再与后来到达且时间对齐的观测比较；还要区分无动作条件的预测与所执行动作的后果。其计算与语义均超出当前低成本探针，本轮不安排。

**方向一：动作关注的位置是否覆盖新的视觉事件——下一轮 12 状态小实验协议**

假设是“新出现、遮挡或迁移的局部视觉内容落在动作当前关心的位置”，而不是“世界整体变化越大越该加预算”。保留空间坐标、相机归属和局部匹配，不再对已有全局 RMS 换分母。

取 common33 的 `state[7][4]`（layer 2、第二次去噪、前八个 action query），与 `args[3][2]` 计算逐 head 的世界位置 logits。条件于 world token 做 softmax，另存世界相对于 action token 的总 attention 质量作为诊断；空间图本身不经过动作头。不要预先依据标签挑选 head：固定保留全部 24 heads，主读出使用均值图，逐 head 图仅帮助检查均值是否掩盖空间结构。

视觉变化的主表示用 **layer 0 的 V**：`args[4][0]` 和上一 plan 同一层的 owned copy。这样有两个结构优势：V 没有 RoPE；layer 0 的 K/V 构造发生在第一次 post-block 的文本/本体 cross-attention 之前，减少把本体或文字上下文变化误当图像变化的问题。依据 [MoT._build_expert_attention_io](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/mot.py:151) 和 [MoT._prefill_video_cache_tensor_core](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/mot.py:520)。不要直接用深层 V 的差给“纯视觉事件”命名。

每个当前 patch 在**同一相机**上一帧的 3×3 邻域内找 cosine 最大的 V0 匹配，固定包含原位置；并列近似相等时优先原位置。输出 `novelty_j = clamp(1 - max_cos_j, 0, 2)` 和匹配位移向量。它是特征匹配失败程度，不是可靠的物体检测器或物理光流；重复纹理、遮挡、VAE 感受野和相机运动都会影响它。

空间映射必须从实际输入尺寸、`model.vae.upsampling_factor` 和 `video_expert.patch_size` 推导，并断言网格面积等于 K/V token 数。不得把 token 序号当作无空间含义的一维序列：[WanVideoDiT.prepare](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/wan_video_dit.py:718) 采用 `(f h w)` 展平。当前保存输入为 `[1,3,384,320]`；[训练数据拼接代码](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/datasets/lerobot/robot_video_dataset.py:168) 的布局是顶部 256×320、底部两个 128×160 相机。实现时须再核对 rollout 预处理与该布局一致；邻域匹配和 shuffle 不得跨视图拼接边界，边界附近的混合感受野单独标记。

初次只注册三个读出，不训练组合器：

| 读出 | 定义与解释 |
|---|---|
| 关注区新事件富集 | 每个视图内 `sum(p_j * novelty_j) - mean(novelty_j)`，其中 p 在该视图重新归一化；分别保留三视图数值。正负都只是空间关系，尚未指定收益方向。 |
| 关注位置的匹配迁移 | `sum(p_j * displacement_j)` 的二维向量，并记录是否由少数不唯一匹配主导；按视图分别保存。 |
| 空间关联对照差 | 同一 novelty 图做固定、视图内 patch permutation 后，重算富集。保存真实读出与 permutation 分布，观察空间配对是否提供了额外信息。 |

在线可用性：当前 q/K/V 已在 common33 可读，需保存上一 plan 的 V0 和视图元数据；首 plan 无历史时输出 validity=false，不能伪造“无变化”。增量成本为一次八 query 的显式 QK/softmax、局部 cosine 匹配和空间统计，**零额外完整 Transformer fresh block**，但不是零时间/零显存成本。旧 collection 仅保留部分层的历史汇总，不能从已有 FEATURES.npz 还原这份空间 V0；下一轮需在原始历史输入重放时采集。离线重放上一观测的 VAE/prefill 成本必须单列，在线正常运行则复用已有历史 cache。

固定开发子集如下，均从 [STATES.json](/data/code/FastWAM/audit_runs/rescue_signal_search_20261113_v1/STATES.json) 检查过 `previous != null`。完整 ID 是身份键，禁止只按相似名称匹配。标签来自已公开的 [LABELS.json](/data/code/FastWAM/audit_runs/rescue_signal_search_20261113_v1/LABELS.json)，用于保证机制例覆盖，不代表均衡抽样。

| 完整 state_id | 已知 delta_sr | 选例目的 |
|---|---:|---|
| `hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb` | +1 | mug8 p6 救回例 |
| `hanging_mug_0009_p0006_ec77de6b4baacb148dbf` | 0 | mug9 p6 平例 |
| `hanging_mug_0009_p0007_1d12006647f5c343a3c6` | 0 | 紧邻平例，检查空间读出稳定性 |
| `handover_block_0003_p0001_17e4c5a03b2322d9de46` | +1 | handover 救回例 |
| `handover_block_0003_p0005_e0124d318ee8b5b82865` | 0 | handover 早期平例 |
| `handover_block_0003_p0021_0cd764b922074451d3ef` | 0 | handover 后期平例 |
| `hanging_mug_0000_p0010_3980cc3ac26eb6255c3f` | -1 | guard 害例 |
| `hanging_mug_0000_p0020_7704e0ac16cc59419cbd` | -1 | guard 害例 |
| `hanging_mug_0000_p0029_a68b27f6e30ac3a0aa58` | -1 | guard 害例 |
| `hanging_mug_0003_p0010_31eeae9a93254e190f94` | -1 | guard 害例 |
| `hanging_mug_0003_p0021_31cfdc343c7476bff1aa` | -1 | guard 害例 |
| `hanging_mug_0003_p0032_416a5204608105893c7d` | -1 | guard 害例 |

这是 2 个正例、6 个害例、4 个平例；任务和场景明显不均衡。小实验只能回答空间机制是否值得继续，不能估计部署 SR、拟定可推广阈值或承诺 top-k 效果。

执行顺序固定如下，先校准再联接标签：

1. **收集与冻结输入。** 在新实验目录记录这 12 个 state ID、当前/历史输入哈希、当前源码模块路径与哈希、视图布局、张量形状、common33 计数。只需当前 common33 与历史观测 V0；无需完整 97/165 suffix，无模拟器 rollout。不得改本目录已经冻结的 `branch_probe.py`。
2. **same-image 数值控制。** 使用同一 current V0 同时充当 current/previous，attention 保持不变。novelty 的最大值应不超过 `1e-5`，位移在优先原位置的 tie 规则下为零，富集为零。零范数 patch 需 validity 标记，不能静默当成真实事件。重复图必须保持输出确定性；读取前后 common33 suffix 输入应逐张量不变。失败先归为实现/数值问题，不分析收益标签。
3. **可控空间校准。** 在张量副本中对唯一匹配的 patch 构造一格位移，检查位移方向、行列顺序、视图边界；重复背景 patch 不用于此项通过率。再将 novelty 图在各自视图内用固定 seed `20261113` 做 32 个 permutation，保留相同数值分布，仅打乱与 attention 的位置关系。此操作只影响诊断副本，绝不写回模型 K/V。合成局部事件落入/移出固定关注区时，富集应按定义改变，否则淘汰该实现。
4. **无标签空间检查。** 先写 `SPATIAL_CALIBRATION.json`、真实/置乱 attention–novelty 图和三视图统计，再打开收益标签。记录平均 attention 图是否近似均匀、真实读出相对置乱的变化及哪些图只显示相机边缘。真实关联不必一律高于置乱，因为“关注不到事件”也可能是候选机制；但若所有状态的空间配对几乎不起作用、所有地图只反映固定边界或读出退化成全局变化，就停止这一方向，不扩大 GPU 批次。
5. **最后才做已有标签诊断。** 校准完成并保存 receipt 后，联接上述已知 delta_sr。重点展示 mug8 p6 对 mug9 p6、handover p1 对 p5/p21、各 guard 害例的地图与标量；不要在 12 状态上搜索 head、邻域大小、阈值和几十个归一化公式。对已有 world-change / action first2 指标检查重复性；若只有幅值重排、没有可解释的空间差异，就淘汰。若有新空间结构，只提出下一次独立机制对照，不能直接升级为部署规则。

预期产物是独立的空间校准 receipt、12 行特征表、逐视图空间图和一段“继续/停止”的机制结论。当前文档不创建这些运行产物，也没有启动此协议；先看本轮 branch42 完成结果再决定。

**方向二：两个预算分支对当前图像的匹配是否不同**

在第三步真实预算分叉之后，对两个 branch 的实际 latent，在同一下一 timestep、同一 action 层构造 Q。最便宜的首试固定 layer 0；也可在后续单独实验中经过共享 cached 层到 layer 2，但不在本次同时搜索层。`ActionDiT.prepare` 与 [MoT._build_expert_attention_io](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/mot.py:151) 已提供编码、timestep modulation、Q projection、RMSNorm 和 RoPE，无需执行完整 fresh block。

分别计算 Q 对当前世界 K 和两个固定错配世界 K 的 log-partition，比较 `(correct-minus-distractor margin)_165 - (correct-minus-distractor margin)_97`。错配图可来自固定校准库或已发生的历史；不能使用当前之后的真实帧。当前与错配 K 应具有同一网格和 mask，保留 per-head 结果，先验证这个检索边际有内容区分力。它是学习到的注意力匹配偏好，不是训练过的成功概率、奖励函数或完整动作误差。

在线可算，不要求连续历史（有固定校准 K 库即可）。相对 branch probe 增加两次 prepare/Q 投影及每分支三组 QK，零额外完整 fresh block；记录投影、显存和延迟成本。短实验先查两个 branch 的 Q 在 native dtype 下是否实质相同，再查 correct image 能否区别于错配图。如果无可分辨变化、无法识别图像内容，或只复现 branch 动作幅值，这一机制立即停止，不靠翻转符号挽救。

**方向三：局部视觉内容是否因预算而改变动作**

根据 common33 的关注地图预先选定一个小矩形 patch 区域，在 layer 7/29 的世界 V 上将该区域替换为同相机邻域均值，**保持 K、mask 和 token 数不变**。这样避免整世界 ablation 同时改变 attention 分母；仍应称为内部特征干预，而不是图像级因果事实。

对每个真实分支重算该 fresh 层的 attention、完整 `_apply_expert_post_block_tensor`，然后用原 cached residual 完成当步；比较干预前后 `clean165-clean97` 的方向、夹爪和时间位置变化。再做等面积、同相机随机区域对照。必须包含完整 post-block，因为 [该函数](/data/code/FastWAM/audit_runs/action_residual_acs_20261019_v1/source/src/fastwam/models/wan22/mot.py:131) 还有文本/本体 cross-attention 和 MLP，不能继续把 attention 线性投影冒充真实分支反应。

不需历史，可在线计算但开销较高：两个预算 × 目标/随机两种区域，共四次额外 attention 与四次完整 post-block，加 cached tail/head；已捕获 Q/K/V 可复用，不能称为零 fresh 等价成本或免费信号。它适合方向一发现空间事件后的很小机制对照。若关注区域和随机区域产生同样的方向变化，或者改变只反映普遍幅值缩放而无预算特异性，则淘汰，不扩大完整 rollout。
