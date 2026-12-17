# 世界—动作计算价值：开发数据筛查

仅使用历史已暴露的 train/validation；没有读取旧 test，没有动态闭环 SR。
训练结果采用双层留一任务 OOF；validation 仅按预测分位校准成本阈值，其结果仍是开发诊断。

| 范围 | 方法 | 实际平均调用 | 平均 RMSE8 | 对同直方图随机的改善 | gain Spearman |
|---|---|---:|---:|---:|---:|
| train_nested_task_oof | baseline | 136.667 | 0.0039203 | -0.0002632 | 0.0972 |
| train_nested_task_oof | plus_interaction | 136.667 | 0.0039203 | -0.0002632 | 0.0936 |
| train_nested_task_oof | plus_world | 137.375 | 0.0036345 | 0.0000069 | 0.0908 |
| train_nested_task_oof | plus_residual | 136.667 | 0.0039203 | -0.0002632 | 0.0881 |
| train_nested_task_oof | interaction_only | 136.667 | 0.0035564 | 0.0001008 | -0.1868 |
| train_nested_task_oof | motion_only | 134.542 | 0.0033814 | 0.0003227 | -0.1597 |
| validation_calibrated_development | baseline | 136.667 | 0.0033203 | 0.0001334 | -0.0335 |
| validation_calibrated_development | plus_interaction | 136.667 | 0.0033203 | 0.0001334 | -0.0373 |
| validation_calibrated_development | plus_world | 136.667 | 0.0032867 | 0.0001670 | -0.0189 |
| validation_calibrated_development | plus_residual | 136.667 | 0.0033155 | 0.0001382 | -0.0454 |
| validation_calibrated_development | interaction_only | 136.667 | 0.0034504 | 0.0000033 | 0.3290 |
| validation_calibrated_development | motion_only | 136.667 | 0.0034818 | -0.0000281 | -0.2167 |

改善为同候选直方图随机期望误差减去该方法误差，正值表示分配优于随机。
不同方法实际调用可能不同；不能将未匹配成本的误差差值直接归因于信号。
阈值只根据预测分位设置且不小于零，不用 validation 真实 gain 选阈值，也不为填满预算选择预测负收益状态。
随机区间是条件分配分布；task→episode bootstrap 为固定预测下的开发诊断区间，未涵盖训练重拟合不确定性。
各任务结果、gain预测指标、固定两档对照、随机与oracle以及分组区间详见 SUMMARY.json。
下一阶段需冻结选择器，在新数据上确认信号增量并实测选择器时延，再进入动态闭环SR。
