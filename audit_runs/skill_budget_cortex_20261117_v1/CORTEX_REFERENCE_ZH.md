# Cortex 参考核实

核查日期：2026-11-17。

论文为 [Cortex: A Bidirectionally Aligned Embodied Agent Framework for Long-horizon Manipulation](https://arxiv.org/abs/2607.05377)，版本 v1。项目及公开代码见 [项目页](https://steinate.github.io/cortex.github.io/) 与 [官方仓库](https://github.com/InternRobotics/Cortex)。

## 可以直接参考的部分

论文把任务分解为有限词表中的技能，并将当前子任务与已完成进度一起传给执行器。标注时结合视觉、机器人状态与动作的时间变化来定位边界；训练时专门增加转换附近的样本。可以借此建立“当前技能＋阶段＋历史进度”的分析接口。[原文 3.1–3.3、A.1–A.3](https://arxiv.org/html/2607.05377v1)

我们用这个接口研究预算需求，不改变现有 FastWAM 的全局任务指令，也不把 Cortex 的端到端性能当作本项目动态预算有效的证据。

## 32 类推理词表与 16 类标注脚本

固定的官方代码提交为 `d2a9795b15aff369314b260d2727d7a0cdbf0b46`。

| 位置 | 核实情况 |
|---|---|
| 论文附录 A.3 | 给出 32 个标准技能名称 |
| [推理接口 eval_utils.py](https://github.com/InternRobotics/Cortex/blob/d2a9795b15aff369314b260d2727d7a0cdbf0b46/cortex/inference/eval_utils.py) | 程序提取的 32 个名称与论文逐项一致 |
| [标注器 vlm_annotation.py](https://github.com/InternRobotics/Cortex/blob/d2a9795b15aff369314b260d2727d7a0cdbf0b46/cortex/annotation/vlm_annotation.py) | 另用 16 类；其中 Move 专指底盘位移，不包括手臂接近、抬升或调整位置 |
| [标注流程说明](https://github.com/InternRobotics/Cortex/blob/d2a9795b15aff369314b260d2727d7a0cdbf0b46/docs/annotation.md) | 自动初标、少量人工校正、再利用视觉与状态动作信息细化其余轨迹边界 |

两份词表及来源 SHA256 存在 `CORTEX_VOCABULARIES.json`，上游许可证保留在 `references/CORTEX_LICENSE.txt`。这里只提取资料，没有导入执行上游标注脚本，没有调用外部 VLM API。

## 用于本地任务的语义对齐

下列中文说明是我们针对本地任务的操作性解释，不声称是 Cortex 给出的逐字定义或精度等级表。

| Cortex 技能 | 本地用途 | 为预算分析增加的区分 |
|---|---|---|
| Pick | 取得物体并建立持物关系 | 接近、对齐、夹持建立、提起 |
| Place | 将所持物体放向指定区域/容器/支架 | 运输、目标定位、支撑建立或投放、释放 |
| Handover | 把物体由一只手交给另一只手 | 送物、接收手靠近、建立接触、原手释放 |
| Press | 操作闹钟顶部等按压目标 | 接近、接触、施压、撤回 |
| Stack | 将积木放到另一块积木上 | 目标定位、支撑稳定、释放 |
| Release / Retreat | 在确有独立语义依据时表示放开或撤离 | 与 Place/Handover 内部阶段避免重复统计 |

这张技能表能帮助说明“正在做什么”。哪一步对预算敏感，需要用已有配对点及后续同状态干预验证。不能直接把抓取等同于高预算、移动等同于低预算。

本实验也不直接移植离线全轨迹分段：离线方法可以看到后续事件，在线预算决策只能使用当前与过去信息；失败、重试与双臂并行会偏离固定单调技能序列。
