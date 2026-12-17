# 世界—动作计算价值：开发数据筛查

仅使用历史已暴露的 train/validation；没有读取旧 test，没有动态闭环 SR。
训练结果采用双层留一任务 OOF；validation 仅按预测分位校准成本阈值，其结果仍是开发诊断。

| 范围 | 方法 | 实际平均调用 | 平均 RMSE8 | 对同直方图随机的改善 | gain Spearman |
|---|---|---:|---:|---:|---:|
| train_nested_task_oof | baseline | 148.969 | 0.0029177 | 0.0001613 | 0.1782 |
| train_nested_task_oof | plus_interaction | 149.531 | 0.0029185 | 0.0001483 | 0.1716 |
| train_nested_task_oof | plus_world | 150.094 | 0.0029107 | 0.0001437 | 0.1829 |
| train_nested_task_oof | plus_residual | 149.812 | 0.0029099 | 0.0001507 | 0.1638 |
| train_nested_task_oof | interaction_only | 150.094 | 0.0029290 | 0.0001254 | -0.1328 |
| train_nested_task_oof | motion_only | 148.688 | 0.0031965 | -0.0001113 | -0.3041 |
| validation_calibrated_development | baseline | 149.812 | 0.0029309 | 0.0000685 | -0.0299 |
| validation_calibrated_development | plus_interaction | 149.812 | 0.0029309 | 0.0000685 | -0.0257 |
| validation_calibrated_development | plus_world | 149.812 | 0.0029552 | 0.0000441 | -0.0796 |
| validation_calibrated_development | plus_residual | 149.812 | 0.0029167 | 0.0000827 | -0.0512 |
| validation_calibrated_development | interaction_only | 149.812 | 0.0028830 | 0.0001163 | 0.3573 |
| validation_calibrated_development | motion_only | 149.812 | 0.0030078 | -0.0000085 | -0.0795 |

改善为同候选直方图随机期望误差减去该方法误差，正值表示分配优于随机。
不同方法实际调用可能不同；不能将未匹配成本的误差差值直接归因于信号。
阈值只根据预测分位设置且不小于零，不用 validation 真实 gain 选阈值，也不为填满预算选择预测负收益状态。
随机区间是条件分配分布；task→episode bootstrap 为固定预测下的开发诊断区间，未涵盖训练重拟合不确定性。
各任务结果、gain预测指标、固定两档对照、随机与oracle以及分组区间详见 SUMMARY.json。
下一阶段需冻结选择器，在新数据上确认信号增量并实测选择器时延，再进入动态闭环SR。
