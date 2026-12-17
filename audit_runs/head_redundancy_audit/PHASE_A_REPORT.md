# RoboTwin head 相似度审计：Phase A

截至 2026-10-09，采集和分析均已成功。**Attention pattern 相似，不保证投影后的 head 输出也相似；能否安全删边仍需 Phase B 因果干预。**

- 数据：12 个任务、每任务最早 episode 的 3 个 frozen states，共 36 states；N=10，12 个预定层，每层 24 heads，共 3,312 个同层 head 对。
- 方法：在同一 state、denoising step、action query 上比较 attention cosine 和 `Z_h = O_h W_O,h` cosine；共享 projection bias 不分摊给 heads，残差 gate 另做敏感性分析。
- 数值核验：全部采集的 baseline 与原始输出逐位一致；投影分解最大相对误差约 `1.94e-7`。SCO 分析作业检查了完整数组的形状、有限性和数据来源。
- 结果：attention 与投影输出相似度的层内 Spearman 相关范围为 **−0.186 至 0.681**；**7/12 层的绝对值小于 0.25**。例如 L15 为 −0.186、L0 为 0.535、L29 为 0.681。跨层差异明显，不能用 attention similarity 统一替代 output similarity。
- 已冻结 **67 个候选 head 对**，覆盖高／中／低输出相似度、同／不同模态偏好、attention 高而 output 低等类别；不存在的层内类别已记录。每个候选预生成 24 个随机对照备选，共需筛选 **421 条唯一 modality edges**。

这批数据用于开发，曾参与已有 RoboTwin head-aware 研究；上述相关性是观察结果，不是独立确认、功能冗余证明或成功率结论。尚未得到联合删除误差及交互残差 `J`，也尚不能判断 redundancy-aware pruning 是否有效。

下一步：先在状态 0 上试跑单边筛选，验证干预及动作缓存；再完成开发集筛选，匹配单边 relevance 接近的随机对照，冻结完整配对后测量单独／联合删除。

数据与图：

- [相似度散点图](plots/attention_vs_output_similarity.png)
- [投影输出相似度热图](plots/head_similarity_heatmap.png)
- [逐层相关系数与配置](diversity/PHASE_A_DESCRIPTIVE_SUMMARY.json)
- [跨任务相似度排序稳定性](diversity/similarity_stability.csv)
- [冻结候选对](pair_selection_v1/candidate_pairs.csv)
- [分析协议](PROTOCOL.md)

作业：采集 `pt-2rv569vg`、`pt-i4nskyxj`、`pt-wa2ib9vg`、`pt-njuj0azu`；CPU 分析 `pt-trbfcpzk`。全部 SUCCEEDED。
