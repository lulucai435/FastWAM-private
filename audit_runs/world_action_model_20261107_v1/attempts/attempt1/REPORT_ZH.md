# 世界读取分离：8个真实状态的模型筛查

8个固定development状态，各来自一个任务。结果用于机制与速度筛查，不是新任务泛化或闭环SR。
所有方法在同设备、同观察与噪声上运行；动作loop使用torch.compile + CUDA Graph，上游图像、文本和video prefill保持原生eager。
no_mask_full仅移除混合action/world self-attention中的全True mask；文本/本体cross-attention的mask保留，不能把它称为全模型最强精确实现。
完整调用wall包含已解码CPU输入的设备搬运、原生infer_action和CPU动作返回；不包含磁盘解码、仿真器、初始化或编译。

| 方法 | 前8 RMSE均值 | 全32 RMSE均值 | action wall ms | 完整调用wall ms | 完整wall相对no-mask下降 |
|---|---:|---:|---:|---:|---:|
| native_full | 0.0000000 | 0.0000000 | 37.244 | 130.762 | -1.06% |
| no_mask_full | 0.0022543 | 0.0022761 | 36.382 | 129.397 | 0.00% |
| worldcache2_terminal | 0.0022153 | 0.0023272 | 36.173 | 136.342 | -5.37% |
| worldcache4_terminal | 0.0022806 | 0.0024438 | 35.690 | 133.614 | -3.26% |
| global50 | 0.0029629 | 0.0029411 | 21.125 | 120.256 | 7.06% |
| exchange138 | 0.0032933 | 0.0034688 | 17.827 | 117.991 | 8.81% |

时延表为8个状态各自7轮中位数的均值，具体分布/P95/交错顺序见JSON与逐状态CSV。

| 方法 | fresh整块 | joint attention | world分支 | action分支 | world缓存命中 |
|---|---:|---:|---:|---:|---:|
| native_full | 300 | 300 | 0 | 0 | 0 |
| no_mask_full | 300 | 300 | 0 | 0 | 0 |
| worldcache2_terminal | 300 | 0 | 180 | 300 | 120 |
| worldcache4_terminal | 300 | 0 | 120 | 300 | 180 |
| global50 | 165 | 165 | 0 | 0 | 0 |
| exchange138 | 138 | 138 | 0 | 0 | 0 |

不同列是不同计算单位，不能把180次world读取与138次完整块调用直接当作同成本。world缓存仍保持所有投影、FFN与action分支fresh。

数值门禁继承RMSE32≤0.02、maxabs≤0.25，用于拒绝实现/后端异常；通过并不意味着数值底噪可忽略。no-mask和fresh-split与native的每状态差异、world-cache相对这两者的误差均单列保存。
若fresh-split的RMSE8底噪不小于world-cache相对fresh-split的误差，则标为numerical_floor_confounded，不能把误差变化全部归因于缓存。

| 方法 | RMSE8 vs no-mask | RMSE8 vs fresh split | 数值底噪混杂状态数 |
|---|---:|---:|---:|
| worldcache2_terminal | 0.0023432 | 0.0024132 | 3/8 |
| worldcache4_terminal | 0.0022740 | 0.0025180 | 3/8 |

刷新2的步骤为[0,2,4,6,8,9]，刷新4为[0,4,8,9]；末步全部fresh，与前一微基准不同，不能直接移用其速度。
下一步只在完整调用收益、动作误差及相对global50/exchange的权衡均值得继续时扩大；本轮不自动启动SR或重新选择预测器。
