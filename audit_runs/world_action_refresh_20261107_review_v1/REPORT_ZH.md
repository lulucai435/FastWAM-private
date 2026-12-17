# 世界读取微基准独立复核（2026-11-07）

作业 pt-1iu7fafn 已成功完成。H100 80GB，PyTorch 2.7.1+cu128；20个组合全部通过数值门禁、实际分支调用计数、CUDA Graph/eager逐位一致及缓存重置检查。17项封存来源与结果/报告哈希均核验，worker退出码0。

当前120世界token配置下，应以去掉全True mask的精确联合计算为强基线。下表时延是单层10步attention序列，不是整模型。

| world刷新间隔 | 精确联合event ms | world缓存event ms | event时延下降 | 同步wall时延下降 |
|---:|---:|---:|---:|---:|
| 2 | 0.15115 | 0.13433 | 11.13% | 10.75% |
| 4 | 0.15060 | 0.11899 | 20.99% | 19.90% |

world缓存相对强基线仍有约11%/21%的attention event收益，已经通过原先的停止门槛，值得做小规模整模型筛查。仅去掉全True mask本身就让attention event下降约31.6%；这部分属于精确执行优化，不能算成缓存贡献。

fresh split在120 tokens上比no-mask联合计算慢约12.8%–13.1%，说明拆分有成本，world缓存的收益来自跳过部分world分支后覆盖该成本。完整attention缓存更快，但它的合成误差不同，且本次仍使用带mask的路径，尚不能作为最强缓存对照。

数学等价不等于BF16逐位等价：no-mask与native存在小数值差异，fresh split相对native最大relative L2约0.0030，均通过事先设置的1%门禁。缓存后的合成attention relative L2约0.218/0.231，不能据此推断真实动作质量好或坏。

7次graph event样本波动小，120tokens world_cache的全距/中位数约0.04%–0.05%；这只能说明本次计时稳定，不能排除固定臂顺序、温度、频率或单卡单次实验的偏差。不得据此给出泛化置信区间。

当前尚未验证投影、FFN、上下文注意力、video prefill、完整模型编译后的速度，也没有新的动作RMSE或SR。世界QK/PV仅占所列核心FLOPs约3.37%，但内核调度/访存使FLOPs份额不等于时延份额。

下一步分两层：先验证整模型精确no-mask联合计算的数值行为与wall；再比较world缓存间隔2/4相对这个强基线的增量收益。用8个已有development状态，4个主臂为原生full、no-mask full、world缓存2、world缓存4；fresh split作为单独门禁。额外在同机同状态跑global50和exchange两个已有部署参考，不能借旧硬件的速度。

保留末步fresh：间隔2为[0,2,4,6,8,9]，间隔4为[0,4,8,9]。在完整模型中交错测量wall、前8/全部32动作误差。刷新表与当前微基准不同，不能直接搬用其加速数字。该筛查先隔离attention机制，其他层运算保持fresh；它不会自动成为global50的替代方法。若有效，之后还需同wall的no-mask整attention缓存对照，并验证能否与global50/exchange共同使用。

可复用已有model_io加载和legacy_runtime.adapt_infer输入捕获，在frozen ActionLoop.make_step的原attention位置替换真实分支，保留前后投影、门控、FFN和scheduler次序。旧ProbeLoop先计算完整native再替换，不能作为速度实现。逐层缓存必须每次planning reset，CUDA Graph输入/缓存地址固定，全True mask条件显式检查。详细入口、风险与8个明确状态见 NEXT_SMALL_EXPERIMENT.json。

复核脚本：`python audit_runs/world_action_refresh_20261107_review_v1/audit.py`。完整数据见 AUDIT.json。
