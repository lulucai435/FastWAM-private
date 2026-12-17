# 首次 plan 升预算的三个缺失对照

只补跑远处交接积木 scene1、pilot 挂杯 scene1、近处挂杯 scene3。
每条第1次 plan 用165，随后全97；引用原固定97失败对照。
保持原场景文件、初始位置扰动、指令、RNG、模型、预算表和执行8步设置。
首plan当前图像/状态/物理观察必须与原对照完全一致；此后真实闭环继续。
成功与否均保留，不按结果追加窗口。视频、逐plan输入动作和层调用均保存。

启动：`python launch_local.py local_20261120_01`。恢复使用新 attempt 名称。
输出：`results/REPORT_ZH.md`、`results/RESULTS.json`、`jobs/COMPLETE.json`。
汇总区分本次3条、全部11个已知可救回场景，以及全部已测首plan升级的失败样本。
后两者都是经过选择的开发样本，不是整体SR评估。
