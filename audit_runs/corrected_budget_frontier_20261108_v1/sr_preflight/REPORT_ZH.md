# 本地闭环 SR 可行性预检

2026-11-08。当前本地环境能执行 CUDA 推理，但不能执行 RoboTwin 渲染，因此尚不能在此环境启动闭环 SR。此结论来自实际无模型测试，不是根据 GPU 型号推测。

后续补充已查明历史SCO与本地的具体差异：整张H100/驱动能力all，对应本地H100 MIG3g.40gb/图形库缺失。NVIDIA官方文档进一步确认H100 MIG没有Vulkan支持；见[SCO_LOCAL_DIFFERENCE_ZH.md](SCO_LOCAL_DIFFERENCE_ZH.md)。下面保留初次预检时的原始证据。预算扫描完成后的SR候选已经改为weighted124与terminal97，取代本文早期的“修正G50＋一个低预算候选”建议；见[新候选表](../NEXT_SR_CANDIDATES.json)。

## 已执行的最小测试

复用 `scripts/diagnose_robotwin_render.py`，RoboTwin 源为 `audit_runs/weighted138_sr_20261104_v1/robotwin_root`。脚本以独立子进程测试 CUDA、原版 `script/test_render.py` 和最小 64×64 相机渲染。使用历史已验证的 NumPy 1.26 / RoboTwin dependency overlays、系统 libffi，并在启动 Python 前按用户指令将宿主驱动目录放到 `LD_LIBRARY_PATH` 最前。

| 测试 | 结果 | 实际证据 |
|---|---|---|
| CUDA 张量运算 | 通过 | H100 MIG 3g.40gb，PyTorch 2.7.1+cu128；加载 `/usr/lib/x86_64-linux-gnu/libcuda.so.580.95.05` |
| RoboTwin 原版 render 自检 | 未通过 | 打印 `Render Error`；原脚本捕获错误后退出码为 0，不能把退出码当成功 |
| 最小 SAPIEN renderer | 未通过 | 在 `sapien.SapienRenderer()` 处失败，尚未创建场景或拍摄图像 |

精确错误：

```text
ERROR: libGLX_nvidia.so.0: cannot open shared object file: No such file or directory
RuntimeError: failed to find a rendering device
```

运行环境只有 Intel、Mesa lavapipe 和 Radeon 的 Vulkan ICD，未发现 NVIDIA ICD；`vulkaninfo` 也未安装。观测支持“当前容器没有可用的 NVIDIA 图形渲染环境”，不单独证明所有 H100 或所有 MIG 环境均不能运行此模拟器。没有安装驱动、更改模拟器渲染器或修改历史封存代码。

全部测试已退出，没有加载 WAM、没有执行策略动作、没有产生新的 SR episode，也没有提交 SCO。原始日志和机器可读结论：

- [结果](renderer/result.json)
- [CUDA](renderer/cuda.log)
- [原版渲染](renderer/original.log)
- [最小 renderer 的完整异常](renderer/instrumented.log)
- [环境与 ICD 清单](renderer/inventory.json)

## 本地和另一台服务器的分工

本地继续运行相同观测上的候选动作质量与同机推理耗时测量。闭环 SR 移到用户已准备的另一台服务器前，必须先通过相同的无模型渲染预检；该机器尚未被本次测试验证，不能直接承诺能运行。

用户已下载的 `FastWAM_world_action_value_transfer_20261107_v1.tar.gz` 是离线探针迁移包。现有迁移文档明确没有打包大模型权重、虚拟环境或模拟器运行资产，因而解压成功不等于具备 RoboTwin SR 环境。SR 还需要冻结的 RoboTwin source、模拟器 assets/description、dependency overlays、checkpoint/shared weights、canonical pair 记录，以及新候选的独立 SR adapter / manifest。应复制到新实验目录并记录来源，不能改写历史 sealed manifest 来迁移路径。

渲染通过后，再移植既有 `weighted138_sr_20261104_v1/gpu_preflight.py` 的验证逻辑，对新候选分别核对真实调用量、同输入重复推理、缓存/图重置与场景哈希。旧文件将候选固定为 weighted138，其既往 PASS 不能代替新候选预检。

## 最小配对 SR 建议

以下是待父任务冻结候选后的建议，尚未启动或把方案登记成已完成实验。

1. 保留两个历史对照：G50 165 调用、exchange1 138 调用。先用 hash 审计复用同一 canonical 场景上的历史 SR；这些历史时延不能与另一台服务器直接求加速比。
2. 最小新增两臂：一个冻结的修正 G50（165 调用）和一个在本轮离线误差/真实耗时检查后预先选定的较低预算候选。后者优先回答 124 或更低预算是否仍有闭环可用区间；不能根据试跑 SR 反复挑任务或改候选再报告同一批数据为盲测。
3. 沿用 `weighted138_sr_20261104_v1/PROTOCOL.json` 的完整 12 任务，每任务 canonical episode 0–9，共 120 场景/臂。两新增臂共 240 次 rollout；任务和场景选择不读取成功标签。该划分是已见场景上的探索性筛查，不是新的盲测。
4. 技术预检可以沿用 `adjust_bottle/0` 和 `open_laptop/0`，但在首次执行策略动作之前结束，不计入 SR。正式 SR 必须覆盖预定的全部 12 任务，不能将两个预检任务的表现当总体 SR。
5. 后续如扩充，按既定 canonical 顺序加入每任务 episode 10–19；缺失或资源中断只记录缺失并重跑原场景，不替换。报告每任务 SR、配对独有成功数、任务/episode 分层区间及实际调用量。速度另在同机同输入下测量。

12 任务为 `adjust_bottle`、`beat_block_hammer`、`blocks_ranking_rgb`、`click_alarmclock`、`handover_block`、`hanging_mug`、`open_laptop`、`open_microwave`、`place_a2b_left`、`place_burger_fries`、`put_bottles_dustbin`、`stack_blocks_three`。场景来源为 `audit_runs/global_dynamic_rollout_20261026_v1/pairs/<task>/<episode:04d>.json`，既有 120 场景哈希清单在 `weighted138_sr_20261104_v1/CANONICAL_SCENES.json`。

静态候选 SR 确定可用预算范围后，才有依据验证每次 plan 选择预算的动态策略；静态策略的逐 episode 成功并集不等价于该动态策略的 SR 上限。
