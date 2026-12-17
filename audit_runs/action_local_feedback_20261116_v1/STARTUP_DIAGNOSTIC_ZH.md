# 局部反馈采集的启动耗时：只读诊断

检查时间：2026-11-17，首个正式 `handover low0` 执行期间至完成后。未修改封存代码、协议、环境、缓存或正在运行的进程，未另启 GPU 程序。

**现有证据支持“使用已有 CuRobo 扩展，但每个新进程仍进入 JIT 检查路径”，不支持“每次重新编译五个 CUDA 扩展”。固定初始化是短窗采集的主要耗时；具体各初始化步骤的耗时占比尚未测量。**

## 已直接核实的事实

共享 `TORCH_EXTENSIONS_DIR` 为 `audit_runs/world_action_temporal_20261110_v1/cache/torch_extensions`。五个扩展的 `.so`、全部 `.o`、`build.ninja` 和 `.ninja_log` 修改时间均仍为 11 月 10 日；本次仅观察到当前加载模块的临时 `lock` 更新。现有 ninja 日志没有本次编译或链接记录。

| 扩展 | `.so` 最后修改时间（本地时区） |
|---|---|
| kinematics_fused_cu | 2026-11-10 15:39:58 |
| geom_cu | 2026-11-10 15:42:55 |
| tensor_step_cu | 2026-11-10 15:44:17 |
| lbfgs_step_cu | 2026-11-10 15:45:50 |
| line_search_cu | 2026-11-10 15:47:42 |

只读进程采样时未见本采集器的 `nvcc`、`ninja`、`ld` 子进程。这是一时点观测，不能据此排除短暂的 ninja 检查；上述产物与构建日志未变化才是没有重新编译/链接的主要证据。

CuRobo 在包内扩展导入失败时，**先打印**“not found, JIT compiling”，再调用 `torch.utils.cpp_extension.load`，例如 [kinematics.py](../../data/robotwin_h64_assets/runtime_deps_v1/curobo-v0.7.8/src/curobo/curobolib/kinematics.py:20)。该提示发生在检查缓存是否需要实际重建之前，因此不能单独用来判断重编译。

PyTorch 的 `JIT_EXTENSION_VERSIONER` 是进程内状态。新进程首次加载时仍会走构建文件生成/一致性检查和 ninja 调用，然后导入缓存动态库；相同内容的构建文件不会重写，无需重新生成目标文件。相关本地代码在 `torch/utils/cpp_extension.py` 的 `_jit_compile`、`_write_ninja_file_and_build_library` 与 `_maybe_write`。

## 文件时间给出的阶段尺度

以下区间使用已存在输出文件的 mtime 近似，属于粗阶段尺度，不是函数级 profiler。

| 执行 | RUNNING→CANONICAL_CHECK | CANONICAL_CHECK→OBSERVATION_CHECKS | collect 内总 wall_seconds |
|---|---:|---:|---:|
| handover preflight | 148.59 s | 2.62 s（1 个 prefix plan） | 151.44 s |
| mug preflight | 147.00 s | 19.73 s（6 个 prefix plan） | 167.03 s |
| 正式 handover low0 | 134.74 s | 2.44 s（1 个 prefix plan） | 151.41 s（含候选与日志） |

`RUNNING→CANONICAL_CHECK` 包含 native 模块导入、processor 配置、模拟器/机器人/规划器建立，以及 canonical 观测与核验。候选执行发生在后面。`wall_seconds` 从 collect 函数内开始，早于它的 Python/torch 导入不包含在该数字内，不能直接替代外部进程总时间。

两次 preflight 的固定初始化约 147–149 s，而共同前缀耗时明显随计划数变化。第一正式分支结果也支持初始化占主要部分。没有证据表明 GPU 在这段时间执行了 WAM：采集器没有构造 WAM 或加载其 checkpoint。

## 尚未量化的原因与未来提速顺序

`/data/code/FastWAM` 所在文件系统为 `fuse.quarkfs_client`。大量 import、JIT 依赖检查和动态库读取可能受到其 I/O 成本影响；当前没有函数/系统调用耗时数据，**不能声称 FUSE 或 JIT 检查独占了上述 147 s**。本次也没有向运行进程附加 profiler。

另一个明确存在的固定工作是原生 [Robot.set_planner](../next_wam_20261022_v1/fastwam_source/third_party/RoboTwin/envs/robot/robot.py:257)：创建左右两个 `CuroboPlanner`。每个构造器又建立单样本和批量 `MotionGen` 并各 warmup 一次，共四次 warmup，见 [planner.py](../next_wam_20261022_v1/fastwam_source/third_party/RoboTwin/envs/robot/planner.py:74)。这些步骤具体花了多少时间尚未单独测量。本次已记录的 `qpos` 动作执行调用的是原生 Mplib TOPP，不是 CuRobo 的目标位姿规划；仍保留完整原生 setup 以维持来源一致性。

后续新版本可按以下顺序验证，均不在本轮九次采集中实施：

1. 先对 native import、processor、setup/planner、canonical、prefix、candidate 和日志分别计时，避免盲目优化；保持原始输入/物理一致性检查。
2. 把已验证、ABI 与 GPU 架构匹配的扩展作为可直接导入的独立依赖包，或在新 wrapper 中按固定 SHA 直接加载缓存 `.so`，测量绕过重复 JIT 检查的收益。不要清缓存重编译，也不能仅通过静音警告判断成功。
3. 为仅做 qpos 重放的采集器验证 CuRobo 延迟初始化，或者使用保持已加载扩展/规划器的持久 worker。原生 `Robot.reset` 已有规划器复用逻辑，但这会改变当前“每候选新进程”的方案，必须在新协议中重新比较完整初始状态、共同前缀状态和同候选轨迹。不能假定复用缓存就自动保留独立性。
4. 若计时证实共享文件系统 I/O 显著，再考虑把已封存依赖放到本机临时磁盘并逐项核对 SHA。缓存目录换位置可能触发新构建检查，需实际验证，而不是直接假定会加速。

本轮保持原九次独立进程采集，已有证据不要求为这些 JIT 提示中断、重提或清理缓存。
