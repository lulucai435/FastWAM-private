# BAC 在 FastWAM 动作分支上的数值核查

对旧版 `adjust_bottle` 闭环执行表，在 RoboTwin 发布的真实 action expert 权重上做了独立逐张量比对。CPU BF16 eager 下，900 个子模块输出、10 次速度预测以及最终的 32×14 个动作元素全部逐位相同。执行表本身是否符合作者运行时的额外刷新规则，需要独立审查；本检查验证的是“给定这张表后，执行器是否正确执行它”。[结果及源码校验值](adjust_bottle.json)

## 如何比对

使用模型 checkpoint 的全部 824 个动作侧参数张量，共 1,020,900,366 个标量。动作初始噪声来自实验保存的 RoboTwin 状态 3。文字特征、每层视频 K/V 使用固定种子生成，文字和动作注意力均包含实际被遮住的位置，30 层的视频 K/V 互不相同。测试从动作去噪循环边界开始，不包含 RGB 编码器、文本编码器、真实视频预填充、CUDA 编译或仿真。

参照路径运行冻结版 FastWAM 的原生 `_denoise_action_with_video_cache`，逐层照常计算所有分支。通过钩子，只在表中要求复用时，把该分支最终要加到残差流的张量替换为它最近一次刷新的值。参照实现根据完整时间索引直接查历史记录；被检实现使用滚动缓存并跳过计算。两者使用相同的原生积分器和已保存的去噪参数。实现使用模型模块的真实前向，没有模拟注意力矩阵乘或重写前馈计算。[独立比对代码](verify_branches.py)

本次表包含 310 次刷新和 590 次复用，覆盖每层三个分支“刷新或复用”的全部八种组合。三种分支的数值相等同时验证了注意力和 FFN 门控、最新缓存选择、跨步索引、分支先后次序以及 FFN 在注意力复用时仍使用当前步调制的处理。

## 移植时明确的语义选择

作者在扩散策略的 TransformerDecoderLayer 里缓存已经完成、即将加回残差流的 SA、CA、FFN 分支。在 FastWAM，每层联合注意力和 FFN 的加性贡献还要乘当前去噪步的门。现有移植缓存**乘过源步门值的完整分支贡献**；命中缓存时沿用当时的门值。指令交叉注意力没有这层门。独立参照严格验证了这一解释。另一种可研究的 WAM 设计是复用门前分支输出，并在目标步重施门控；那属于新消融，不能用本次测试判断优劣。[作者分支缓存实现](../../full_bac_20261021_v1/official_reference/BACInfer/core/diffusion_cache_wrapper.py#L344) · [FastWAM 移植](../../full_bac_20261021_v1/bac_runtime.py#L32)

## 从闭环输入到动作输出的静态检查

- 闭环适配器约束动作长度 32、去噪 10 步、shift 5、seed 42、start sigma 1。进入原生 infer_action 后，只替换动作循环，原始动作噪声生成、观测处理、时间步与 delta 构造以及最终转换至 CPU float32 均来自同一冻结源码。[闭环入口](../../bac50_10scenes_20261126_v1/sr_adapter.py#L130) · [循环替换范围](../../action_residual_acs_20261019_v1/legacy_runtime.py#L38)
- 图回放在每次调用前复制当前动作噪声、文本、掩码、全部视频 K/V 和时间步。提示缓存只缓存文本编码；本体状态由原生模型在每次 plan 重新拼接。图预热会检查同表 eager 对编译图的容差与改变噪声后恢复原输入的可重放性。[图回放](../../action_residual_acs_20261019_v1/legacy_runtime.py#L145) · [预填充和提示缓存](../../video_refresh_20261021_v1/video_policy.py#L38) · [实际 GPU 运行前的数值检查](../../bac50_10scenes_20261126_v1/budget_router.py#L103)

这些检查支持给定掩码时的动作分支计算，不能排除所有 GPU 端到端问题，也不能替代作者实际执行表与迁移执行表的核查。

## 复现

从 FastWAM 仓库根目录运行：

```bash
.venv/bin/python -B audit_runs/bac_transfer_verification_20261129_v1/runtime_audit/verify_branches.py
```
