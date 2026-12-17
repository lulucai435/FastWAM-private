# v2 单状态 Video future probe：实测通过

日期：2026-09-19。任务 `pt-ev928uta`，display name `fastwam-future-probe-smoke-0919-v2`。

结论：**两种执行模式的实现核验全部通过；未执行 rollout，尚不能回答 future residual 是否能预测 prior 可靠性。** v1 的 FAILED 记录未修改；v2 改为公开预注册的同模式旧源码基准，所有数值容差保持不变。

## 运行与证据

- SCO 终态 SUCCEEDED，零重试；创建 15:50:38、开始 17:10:25、完成 17:21:02（均 +08:00），运行 10 分 37 秒。
- 资源：`loop / share-space-01e / computing-cluster-01e-02`，`N6lS.Iu.I10.1` 单 worker、SPOT/NORMAL、1 GPU/22 vCPU/230 GiB；20 分钟执行上限、30 秒终止宽限。
- worker 的 nvidia-smi 和 PyTorch 均确认 NVIDIA H100 80GB HBM3；PyTorch 2.7.1+cu128 / CUDA 12.8。没有由规格名称推断实际 GPU。
- 输入：原 `libero_10/task0/episode0/chunk0` 冻结状态；相同图像、任务、proprio、权重和 action Gaussian noise；H32、proper-N10、原 E10 元数据。不执行环境动作。
- 新源码快照 196 文件，content SHA `ed4f861c8e260c31b50c3ec983f0350076c00b54286b4f67ca05200e68936b0f`。
- 独立进程加载未修改的 Experiment-A 旧源码，106 文件，content SHA `4e6edc5811b753f580c0e730b36cb45366555c329d943a1c84f5f587255ee0fd`。

## 动作与缓存不受影响

| 比较/检查 | eager | compiled |
| --- | ---: | ---: |
| 新代码对旧源码同模式动作 RMSE / max-abs | 0 / 0 | 0 / 0 |
| 新代码对原 compiled 日志 RMSE | 0.00384794944（保留诊断差异） | 0 |
| 开关 cache 导出前后动作 | 逐位相同 | 逐位相同 |
| 运行四个探针前后动作 | 逐位相同 | 逐位相同 |
| KV / conditioning / RNG | 不变 | 不变 |
| 下一次不同输入 planning 后旧 cache 存储寿命 | 通过 | 通过 |
| 每次正常 planning 的 Action NFE | 10 | 10 |

从保存的独立旧源码动作重新计算，旧 eager 与旧 compiled 的 RMSE 为 `0.0038479494677458397`（float64），且旧 compiled 与原日志逐元素相同。由此可确认：**在这个状态上**，v1 的约 0.00385 跨模式差异在没有探针的旧代码中已存在；新代码没有同模式动作回归。不能将这一单状态证据扩大为所有输入的全局保证。

## 四个未来探针

每种执行模式分别使用固定 seeds 0/1/2/3，每 seed 一次未来槽 Video forward，sigma=1、timestep=1000、native slot=1。30 层各 98 个未来 queries、196 个 keys（当前观测+未来）。实际 hooks 每种模式共记录 4 次 Video output head、0 次 Action query、0 次 text embedding 重算；禁止 observation prefill 的检查通过。

| Seed | eager velocity relative-L2 / max-abs | compiled relative-L2 | compiled max-abs |
| --- | ---: | ---: | ---: |
| 0 | 0 / 0 | 0.0069039362 | 0.0625 |
| 1 | 0 / 0 | 0.0072223595 | 0.0546875 |
| 2 | 0 / 0 | 0.0066559291 | 0.04296875 |
| 3 | 0 / 0 | 0.0068064011 | 0.046875 |

比较对象为缓存未来 forward 与完整的“一个观测槽+一个未来槽”Video forward；不是完整两个未来槽训练窗口。原容差 relative-L2 ≤ 0.02、max-abs ≤ 0.25；动作同模式 replay RMSE ≤ 0.001。以上全通过，无阈值放宽。

另直接读取两份 `probe_tensors_compiled_*.npz`，重新计算全部八次 velocity 误差（与记录在浮点精度内一致），并确认每份 `prediction == noise - velocity`，最大误差 0。上述四次 Video NFE 是**每种模式探针本身**的成本，不包含核验所需的完整 Video reference、旧源码模型重放或普通 Action planning。

## 可追溯产物

输出根目录：`/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v2`。

- [RUN_RESULT.json](/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v2/RUN_RESULT.json)：SHA `7597125ec8f435420030d2d2e0efb746b9d856b438f5e2a3603ca49fee28682f`。
- [GPU_SMOKE_COMPLETE.json](/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v2/GPU_SMOKE_COMPLETE.json)：passed=true，结果哈希与上项一致；rollouts_executed=0、experiment_B_complete=false。
- [旧源码动作基准](/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v2/frozen_reference/REFERENCE_ACTIONS.json)：SHA `988e7e26f1184bb06817fa872b2c35c3c146fb11d2938acd6becacc324096a47`。
- v1 结果 SHA 仍为 `b710b51a504a33e5b65e61a053703be5b06c4723657a1e422a75cc0edce47e93`；没有重写历史失败。
- 只读 `verify_future_prior_gate.py` 对 v2 结果和冻结源码复核通过，包含数值/调用/旧基准/全部源码哈希及 69 个受保护路径，不只是检查 passed 字段。

## 下一步与限制

E10 与原生 future slot 的时间对齐检查仍拒绝；此任务没有输出真实 R、AUROC、相关性或散点图。实现核验通过允许准备 E16 单 episode pilot：真实正常 Full planning、四个探针、执行 16 步、训练 cadence 的无损五帧 clip、原 VAE 槽 1 真值、真实 transition 表与分析。仍需单独授权这一新 GPU 任务，不自动提交 full。

总体输入/时间对齐/实现说明见 [FUTURE_PRIOR_FEASIBILITY.md](../../docs/FUTURE_PRIOR_FEASIBILITY.md)。
