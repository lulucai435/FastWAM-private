# 第三轮：空间世界信号发现

根据前两轮的具体漏例重新设计测量：动作关注的图像区域，是否出现当前低预算动作需要处理的新视觉变化？

- 固定12个有历史的开发状态：2救回、6有害、4不变。
- WAM第3层动作query给出视觉patch关注地图；第1层视觉V在同相机局部邻域的当前/历史匹配给出novelty。后者是特征匹配残差，不是未来预测误差。
- 先校准同图、位移方向、视图边界和空间置乱，再联接已知收益标签；不搜索head、邻域大小或大量阈值。
- 当前只计算共同33次fresh block，没有完整预算后缀，也不增加仿真rollout；读出与历史离线prefill分别计时。
- 所有数据仍是按已有结果选择的探索例；12例不能证明完整动态预算策略改善SR。

执行状态见 `jobs/PROGRESS.json` 和 `jobs/local_20261113_01/exit_code.txt`；完成后结果见 `results/REPORT_ZH.md`、`results/spatial_features.csv`、`results/SPATIAL_MAPS.png`。两轮前序发现与坐标修正记录在 `../rescue_signal_branch_probe_20261113_v1/REPORT_ZH.md`。
