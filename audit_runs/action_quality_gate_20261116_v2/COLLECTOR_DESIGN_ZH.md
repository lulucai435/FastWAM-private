# 普通 97 候选的补充特征采集

本采集器只编码已保存的输入，提取完整维度的原生 pooled 表征，不运行新的机器人 rollout，也不生成 165 候选。每个输入运行一次原生视频 prefill 和一次 97 action 路径；每次启动的首个未完成样本额外运行一次完整 eager 97 路径，要求与分段低路径逐元素一致。

源数据来自 `SUPPLEMENT_CASES.json`。`action97` 和 `source_action97` 始终是源文件真实记录的归一化动作，绑定源任务的成功／失败结局。新计算的 eager 动作仅保存为 `replay_action97` 并记录偏差，不继承源标签。`hidden97` 对应新 eager 候选，只作诊断、从主分析排除；公共第一去噪步的 `prefix_hidden` 与当前原生视频 `world` 属于状态编码，可以和真实源动作组合，但仍须在未来统一运行后端时做闭环验证。

保存字段：

- `action97/source_action97`：32×14 源动作，分析端可使用完整前 8 个可执行动作。
- `replay_action97`：32×14 新 eager 输出，无新 rollout 标签。
- `proprio`：14 维机器人状态。
- `prefix_hidden`：第一去噪步最后一层，前 8／全部 32 action token 的均值，保留完整特征维度。
- `world`：视频 V 的第 9／19／29 层，主相机 80 token、左右腕相机各 20 token 均值，保留完整特征维度；没有重新计算 QK 或注意力。
- `hidden97`：最后去噪步隐藏表示，同上池化，仅作诊断。

输出路径为 `features_supplement/<state_id>/{FEATURES.npz,METADATA.json,COMPLETE.json}`。运行信息写入 `features_supplement/runtime/<uuid>/RUNTIME.json`，进度写入 `jobs/SUPPLEMENT_PROGRESS.json`。

在启动模型前，必须通过独立采集 `MANIFEST.json` 的全部文件哈希检查，并核对源 NPZ、输入 payload 和源动作。断点续跑逐项检查 manifest、整个 cases、单行定义、输入、源动作、特征、元数据和运行 receipt 的哈希；变化后不静默接受旧特征。

CPU 输入核查：

```bash
.venv/bin/python audit_runs/action_quality_gate_20261116_v2/collect_supplement.py --audit-inputs
```

封存后 CPU 检查所有输入和已完成状态：

```bash
.venv/bin/python audit_runs/action_quality_gate_20261116_v2/collect_supplement.py --verify-only
```

GPU 主程序为同一路径且不加检查参数；运行环境沿用旧采集 worker 的固定 PYTHONPATH、CUDA/图形库设置与模型资产。加载器仍执行旧模型源码、checkpoint 与统计文件校验。当前文档和采集器本身不表示 GPU 已经运行或已得到新数据。
