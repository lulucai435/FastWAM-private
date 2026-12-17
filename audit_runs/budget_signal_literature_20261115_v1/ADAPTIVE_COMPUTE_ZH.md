# 动态计算文献：D3P、DA-SIP、RealtimeWAM

检索日期：2026-11-15。只核验论文、作者主页和官方代码；本次没有修改实验代码或启动 GPU。

判断：已有工作明确实现了同一个 rollout 内逐次 action generation 动态预算。因此贡献需要落到“针对冻结 WAM，预测增加 ACS 计算的实际收益，并用足够便宜的世界—动作表征完成选择”。下面三篇提供不同组件，均不能直接证明我们的 97→165 选择已解决。

## 1. D3P：最值得借的是干预标签设计

论文：**D3P: Dynamic Denoising Diffusion Policy via Reinforcement Learning**，2025 预印本；作者主页列为 IROS 2026。

- [原文，重点 Empirical Study、Method、Appendix A](https://arxiv.org/html/2508.06804v1)
- [作者主页](https://zoeyuchao.github.io/)

**原文事实。** 随机选专家轨迹中的一个时刻，对动作添加高斯扰动，之后继续同一专家策略，用后续回报监督观察—原动作的回报预测器。Square/Transport 分别收集600/350条episode。正式算法另用 observation、noisy action、noise level 驱动小 adaptor，逐去噪选择步幅；base policy 与 adaptor 通过 DPPO/PPO 联合训练，目标兼顾优势、成功和短去噪链。主要效率口径为 NFE，adaptor 虽小仍有实际开销。参见原文 Appendix A、Method、Metrics。

**它没有证明什么。** 上述关键性实验没有比较同状态的两个计算预算，也没有给出共享采样噪声的预算反事实协议。动作扰动敏感，不能推出额外去噪有益。正式结果包含 base policy 微调，不能直接当作冻结 FastWAM 上预算门的效果。检索论文和作者主页后，未找到可核验的官方代码仓库；这不等于断言代码不存在。

**我们的迁移假设与最小实验。** 保留“单时刻干预后续跑”的设计，把高斯扰动替换为实际 97/165 ACS 选择。对同一模拟器状态、相同当前推理噪声与完整前缀，分别执行97/165产出的前8动作，之后两支都采用同一固定97策略规则续跑。后续根据各自真实状态重新规划，不能强行播放相同动作。标签为：

`ΔR(s) = R(当前165，后续97) − R(当前97，后续97)`。

另以预定的连续2/4次高预算干预建立窗口标签，区分单次可救回与需要连续修正。保留正、零、负收益状态，不能只保留已救回案例。在线只读取共同前缀可得特征；高预算动作和未来结果只用于离线标签。先训练很小的收益分类/回归头，并以任务阶段、动作幅度、随机选择为对照。此为我们提出的预算收益监督方案，不是D3P原方法。

## 2. DA-SIP：逐周期预算已有，难度标签不是计算收益标签

论文：**Dynamic Test-Time Compute Scaling in Control Policy: Difficulty-Aware Stochastic Interpolant Policy**，NeurIPS 2025。

- [官方论文](https://papers.neurips.cc/paper_files/paper/2025/file/49eadcc4a329fc6b74b9f8a82b78cbc3-Paper-Conference.pdf)
- [官方代码](https://github.com/ryaninkook/DASIP)
- [作者主页的代码链接](https://sjlee.cc/)

**原文事实。** 每个控制周期由观察分类难度，再映射到步数、solver和ODE/SDE组合；正文使用三档5/10/20步，难度来自人工标注，约300训练图像/任务。CNN的实测分类开销约23ms，VLM更贵。代码README当前列六阶段、1–100步；与论文正文的三档设定不同，复用时须固定具体版本。它已覆盖“同rollout不同inference用不同预算”的基本故事。

**我们的迁移假设。** 可借其轻量监督分类框架，直接读取 WAM 已计算的低维 pooled feature，省去外部RGB-D编码器；标签改成上面的实际预算收益，而非人工“接近/抓取/移动”阶段。先检验新特征是否在同一阶段内仍能区分正负收益。当前聚类升级集中早期，因此阶段分类器是必须击败的基线。

**局限。** 人工认为困难的阶段与增加ACS刷新真正有益的状态并不等价；该论文未验证我们这种冻结block复用表的97→165收益。23ms也不能自动视为适合本项目，仍需计入当前单次推理时延。

## 3. RealtimeWAM：可直接核验的便宜 motion 门与共享前缀

论文：**RealtimeWAM: How Fast Can I Run My World Action Model?**，2026-10，arXiv:2610.10079。不要与另一篇同名 **One-Step Asynchronous World Action Models**（2610.06617）混淆。

- [论文 §3.4、Appendix E](https://arxiv.org/html/2610.10079v1)
- [官方代码及发布范围](https://github.com/Na2Ssss/RealtimeWAM)
- [runtime.py](https://github.com/Na2Ssss/RealtimeWAM/blob/main/realtimewam/runtime.py)

**论文事实。** 保留10次Euler更新，2F刷新时刻为{0,3}，4F额外刷新{6,9}。第二次完整Transformer刷新后估计粗动作，预测最大末端XYZ位移≤8cm则加算，否则用2F；FastWAM关节动作需先FK，旋转/夹爪不入该分数。93个同输入预测比较中，小位移组相对误差改善较大，但原文明确讨论归一化分母效应；绝对误差下降并未在小位移组更大。

**代码核验。** `runtime.py` 在 index==3 使用 `x − sigma*v` 构造粗clean-action，再反归一化和求motion；直接继续后续积分，不重复Transformer前缀、不额外跑一条完整候选路径。发布仓库只提供OpenWAM runtime，FastWAM和完整闭环评测不在当前release范围内。CPU传输、反归一化与motion计算仍是开销。

**我们的迁移假设。** 共享前缀、当前预测直接读信号的工程原则可以沿用，且motion应保留为低成本基线。迁移到当前97/165表时要检查共同前缀和决策时刻；不能把原文两次完整Transformer刷新直接免费塞入97预算，也不能把第一步的粗动作称为论文相同信号。此前已试过motion，本轮不建议以同一阈值再做大规模重复验证。

**局限。** 这是幅度→精细操作需求的启发式，不是针对97/165的条件收益预测器。对10F参考输出更接近，也不等价于闭环SR更高；仍须用实际预算干预标签判断它在哪里有用。

## 对当前项目的具体取舍

优先借D3P的干预思路建立实际预算收益标签；借DA-SIP的小分类器思路，换成已有WAM表征读出；保留RealtimeWAM式motion作便宜对照。暂不为了借鉴这些方法而复现全部base-policy训练、外部VLM或完整新加速栈。

候选输入应优先是现有前缀的少量世界token池化、动作hidden池化及二者低秩交互；不先重建全层全头注意力矩阵。这里是待验证的设计假设，文献并未保证这些特征可预测预算收益。

最小验证应同时回答：同状态预算收益能否预测；是否超过phase/motion/random；是否能在新场景救回；信号开销是否小于省下的时间。若失败，应区分“额外计算无救回空间”“标签稀疏或不稳定”“输入未含可判别信息”“读出过贵”，不能仅靠增加rollout次数混在一起判断。
