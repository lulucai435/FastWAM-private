# 固定全局预算执行器与 GitHub 交接

目标是让接手方从 GitHub 新分支检出后，用指定模型和 RoboTwin 场景复现固定 97，并能用同一套工具求另一档总预算的执行表、运行固定策略和测速。目标仓库是 [lulucai435/FastWAM](https://github.com/lulucai435/FastWAM)，建议分支名为 `experiment/fastwam-fixed-global-budget`。GitHub 已返回仓库默认分支为 `main`，仓库公开，当前连接具备 push 权限。当前工作区的 `origin` 指向上游 `yuantianyuan01/FastWAM`，且工作区有现成的未提交改动。实施时从目标仓库的 `main` 建独立 checkout 和分支，记录其基线提交，逐项移植与固定预算相关的代码。

## 交付范围

| 交付物 | 来源和复现要求 |
|---|---|
| 求表脚本 | 移植 [schedule_solver.py](../acs_allocation_20261101_v1/schedule_solver.py) 中按全局总次数优化的求解器。输入 `[30,10,10]` 残差相似度和整数预算，输出逐步逐层布尔 mask、每步重算次数、约束和 mask 哈希。明确 `true` 表示复用。 |
| 冻结的执行表 | 从 [预算表库](../corrected_budget_frontier_20261108_v1/SCHEDULES.json) 提取 `terminal_plain_b97`、`global50`（165）。如计划 05 生成了同约束的 `terminal165`，存为独立方法。为每个表记录来源、计算次数、首末步约束、覆盖约束和校准输入说明。 |
| 推理接入 | 将 [ActionLoop](../action_residual_acs_20261019_v1/runtime.py)、[GraphLoop 与适配层](../action_residual_acs_20261019_v1/legacy_runtime.py)、[视觉 prefill 与指令缓存](../video_refresh_20261021_v1/video_policy.py) 的必要逻辑收进项目命名空间。使用发布仓库实际模型做兼容测试，逐项审查本地审计快照对 `ActionDiT`、`MoT` 和 `FastWAM` 的接口改动。 |
| RoboTwin 入口 | 以 [固定预算闭环运行器](../corrected_budget_sr_20261109_v1/sr_adapter.py) 为行为基准。配置支持 `full300`、`terminal97`、`global50`，统一记录 plan 耗时、重算数量、停止原因、各场景结果和 mask 哈希。 |
| 环境与操作手册 | 写明 Python、PyTorch、CUDA、cuDNN、驱动、RoboTwin/SAPIEN、FFmpeg、FlashAttention 等实测版本及安装顺序。区分模型推理依赖与仿真渲染依赖，记录 CUDA 初始化和图形检查命令。 |

工作区的 `audit_runs/` 整体被 Git 忽略。发布时把必要的运行代码、JSON 表和文档放到正常跟踪目录，建议 `src/fastwam/acceleration/`、`configs/acceleration/`、`scripts/acceleration/` 与 `docs/FIXED_GLOBAL_BUDGET.md`。接手方通过参数指定 checkpoint、归一化统计、数据和仿真资源目录；文档记录资源来源及 SHA256。公开分支的文件清单限于可公开的代码、小型配置和说明。模型权重、仿真原始资产、内部挂载地址及 rollout 文件经原有资源渠道交接。

## 可复现环境

历史实测为 H100 80 GB、NVIDIA 580.95.05、PyTorch 2.7.1+cu128、CUDA 12.8、cuDNN 9.7.1，模型使用 BF16。复现设置为 32 个预测动作、执行 8 个动作后重新规划、10 次去噪、`sigma_shift=5.0`、seed 42。安装时以历史环境中实际生效的包版本为准，核对 SAPIEN、FlashAttention、cuRobo 与 NumPy 的运行版本。当前仿真脚本加载了多个本地依赖目录与图形库覆盖层，应将它们逐个表达为可安装依赖或由用户指定的路径，并记录最终导入来源。参考 [历史环境入口](../within_task_state_timing_20261124_v1/runtime_env.sh) 和 [模型资源清单](../action_residual_acs_20261019_v1/BASE_EXECUTION_MANIFEST.json)。

新的环境预检依次确认 `nvidia-smi`、`torch.cuda.is_available()`、GPU 型号、`torch.backends.cudnn.version()`、RoboTwin 离屏渲染与单个图像输入推理。复现 GPU 容器错误 803 时，按 workspace 指令把宿主驱动库路径放在 CUDA compat 库之前；运行仿真时同时核对图形设备。将 CUDA Graph 首次编译与预热单独记录。

## 发布前验证与 Git 操作

1. 只读查看目标 `main` 的最新提交和相对本地基线的差异，创建独立 checkout。逐文件移植，禁止用当前目录的全量快照替代审查。
2. CPU 核对发布的 `terminal97` 与历史表逐格一致、每个 mask 首步可建缓存、求解预算和运行计数一致。记录每张表的 `calls_per_step`，原 terminal97 为 `[30,3,1,1,1,3,22,5,1,30]`。
3. 在 H100 上用固定输入检查 97、165、300 的实际动作层调用和输出。用历史同一输入对比发布版 eager 与 CUDA Graph，记录误差与重放结果。至少跑完一条完整 RoboTwin rollout，确认动作执行、日志和结果文件均可读取。
4. 在干净 checkout 按文档完成安装、求表、单 plan 验证和仿真 smoke。生成一个可审阅提交。用 `git diff --cached --name-status` 和 `git diff --cached --stat` 检查白名单，扫描新增文件里是否有未预期的大文件、本机路径或凭据。
5. 执行阶段将审阅后的提交 push 到目标仓库新分支，核对远端分支 SHA，并把分支链接、提交 SHA、复现命令和 smoke 结果交给接手方。当前轮次交付的是这份执行计划。

交接的完成判据是接手方能用分支中的文档复现固定预算策略并查到每次 plan 的真实计算量。逐步覆盖约束的消融版本另保留独立表名，结果以对应实验的完成状态为准。
