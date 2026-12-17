# 世界读取与动作更新分别刷新：实现阶段

本轮已经实现真正跳过世界注意力计算的最小原型。旧诊断先计算完整 fresh attention 再替换输出；新实现缓存世界分支的归一化读出 `Ov` 和 `logsumexp zv`，命中缓存时只算当前动作分支 `Oa, za`，再按联合归一化权重合并。缓存只在同一10步调用内存在，每次调用重置。

没有安装新依赖或改模型。当前 PyTorch 2.7.1 的底层 FlashAttention 算子已经返回 `output` 与 `logsumexp`。这个接口属于内部接口，因此作业记录实际 schema，并在 GPU 上通过独立 FP32 reference、native 联合计算和 split 计算的数值门禁后才计时。

## 本次可以立即回答的问题

- 在当前真实尺寸附近，拆成两个分支并合并，是否把省掉的计算全部抵消？
- 真正减少 world 调用，是否比“整 attention 缓存”更贵，贵多少？
- 观测到的收益是否仅来自去掉全 True mask，而不是缓存？因此额外加入数学等价的 `joint_no_mask` 强对照。

四个主臂是 native joint、fresh split、world cache、whole-attention cache，附加 joint no-mask。world 缓存和 whole-attention 缓存使用完全相同的刷新时刻：每2步刷新或每4步刷新。计数器和 CPU 单元测试证明缓存命中没有调用 world 分支。

## 尺寸证据与范围

封存 `state_000.npz` 的观测实际是 `[1,3,384,320]`，动作噪声是 `[1,32,14]`。旧冻结配置的 VAE 空间倍率16，视频 patch `[1,2,2]`，所以当前单帧世界 token 数为120。三个相机已经合成为输入图像，不再额外乘3；默认 `future_video_noise=None`，不额外乘未来帧。原模型的 action-to-action 和 action-to-current-frame mask 在这个路径上全部可见。24个头、每头128维来自冻结模型配置。

主形状为 `B=1, H=24, Q=32, D=128, Kv=120, Ka=32`，480个世界 token 仅作规模敏感性对照。所有配置和证据文件哈希写在 `PROTOCOL.json`。合成轨迹使用固定世界 K/V、相关变化的 Q/动作 K/V；合成 attention 差异只能测试实现，不是动作误差或任务质量证据。

## 已完成的本地验证

6项 CPU 测试通过：FP64 fresh split 重建联合 attention；缓存只调用动作分支；每次调用重置且不改输入；固定 query 时世界缓存精确；整 attention 缓存确实复用旧输出；首步缓存读取被拒绝。Python语法和worker语法检查通过。尚无 GPU 时延结果；GPU输出保存在 `attempts/<attempt>/`。

## 新的成本约束

按模型现有尺寸，只计算 self-attention QKV/输出投影、两层 FFN 线性层和 attention QK/PV：每个块共约1.402G FLOPs，其中 world QK/PV 为0.0472G，占 **3.37%**。这个分母尚未包含文本/本体 cross-attention、调制、激活等。计算过程保存在 `FLOP_DIAGNOSTIC.json`。

这不是时延上限：小矩阵 kernel 调度和访存可能占主导。但它意味着不能因“世界token占79%注意力key”就宣称整模型有相同量级的收益。即使缓存让 attention 内核明显变快，FFN/投影仍持续刷新，是否优于整层 G50 必须另外实测。先用几分钟的独立 GPU 作业筛掉没有工程余量的方案，比直接扩展闭环更快。

## 计时与停止规则

计时包括 native 的 KV 拼接、分支合并、缓存读取以及各臂相同的输出收集；分别记录 eager、整个10步attention序列的 CUDA Graph event 和同步单次wall。只有 merge 做 `torch.compile` 融合，这不是完整模型编译。先热身，7轮重复；固定臂顺序存在温度偏差，5%左右的边界收益需要交错复测。

若120 tokens下 world cache 不超过精确 joint no-mask，暂停整模型接入；若仅480有益，也不能声称当前RoboTwin实现提速。若120有清晰收益，下一次最小实验才接入真实单块/完整action loop，并加入投影、FFN、cross-attention和video prefill、测真实输入动作误差，之后再考虑SR。

单作业1 GPU，worker硬限3300秒、30秒强制退出宽限；不加载模型、不启动模拟器、不训练预算预测器。旧封存源码和已有SR实验不受修改。
