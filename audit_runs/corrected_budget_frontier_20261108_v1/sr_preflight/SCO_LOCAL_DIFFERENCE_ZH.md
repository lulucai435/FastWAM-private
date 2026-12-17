# 本地与SCO渲染条件的具体差异

**最新状态：阻塞已解除。**用户切换非MIG整卡后，项目内匹配版本图形库overlay使原版RoboTwin及实际相机拍摄测试全部通过；见[成功复测](nonmig_graphics_overlay_20261108_v1/REPORT_ZH.md)。下面记录的是调整前的差异，不再代表当前环境。

2026-11-08补充排查。先前只报告缺少图形驱动库不够完整；现在结合实际设备清单、SCO历史记录与NVIDIA官方限制，确认有两个独立阻塞。

后续已按用户建议显式设置`NVIDIA_DRIVER_CAPABILITIES=all`，在GPU可访问环境中重跑CUDA与两种渲染测试。CUDA通过，渲染仍报缺少`libGLX_nvidia.so.0`；测试进程euid=0且系统库目录可枚举。该结论只针对当前容器，不证明宿主机没有安装图形库；平台挂载/设备权限可能正是其不可见的原因。见[all复测报告](all_capabilities_20261108_v1/REPORT_ZH.md)。

| 项目 | 历史成功SCO任务 | 本地环境 |
|---|---|---|
| GPU分配 | NVIDIA H100 80GB HBM3，81559 MiB，PyTorch名称无MIG | `nvidia-smi -L`列出H100下的`MIG 3g.40gb`实例 |
| 容器驱动能力 | 创建请求显式`NVIDIA_DRIVER_CAPABILITIES:all` | 现有测试使用`compute,utility`；当前shell变量未设，系统库中没有NVIDIA图形库 |
| NVIDIA Vulkan ICD / GLX库 | 成功运行过SAPIEN闭环；worker显式选择NVIDIA ICD | 没有NVIDIA ICD，找不到`libGLX_nvidia.so.0` |
| CUDA推理 | 可用 | 可用，19分支扫描已完成 |
| SAPIEN渲染 | 可用 | 最小renderer实际报`failed to find a rendering device` |

历史证据：

- [SCO创建代码](../../weighted138_sr_20261104_v1/submit.py)，创建参数包含`--env NVIDIA_DRIVER_CAPABILITIES:all`。
- [SCO已验证资源](../../weighted138_sr_20261104_v1/jobs/0/job_verified.json)：任务`pt-zsxljg2t`，状态`SUCCEEDED`，单80GB GPU规格。
- [SCO历史worker日志](../../weighted138_sr_20261104_v1/jobs/0/attempts/04d91a24-bc65-4361-a303-272234f46b1b/worker.log)：H100 80GB、81559 MiB、驱动580.95.05，PyTorch识别为整卡。
- [本地初次环境清单](renderer/inventory.json)、[CUDA识别](renderer/cuda.log)、[渲染异常](renderer/instrumented.log)。

本次再次只读执行`nvidia-smi -L`，得到物理GPU `GPU-e90cf5ad-d0c1-8ba1-cd95-640909c4a04d`，下面的可用设备为`MIG 3g.40gb`（`MIG-f83ece5d-afe6-5d8f-bc21-b5b2d378b50b`）。它与前次扫描的物理GPU UUID不同，因此不是将前次卡的身份直接假设到当前环境；当前分配仍为同类MIG实例。常见系统库目录中没有`libGLX_nvidia*`，`/usr/share/vulkan/icd.d`和`/etc/vulkan/icd.d`下也没有NVIDIA ICD。

NVIDIA的[MIG部署限制](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/deployment-considerations.html)明确规定：除特定支持`+gfx`的设备/profile外，MIG不支持图形API；H100 MIG不属于这些例外。因此即使补齐用户态库，当前H100 MIG实例仍不具备SAPIEN所需的Vulkan支持。

NVIDIA的[容器驱动能力文档](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)说明，`NVIDIA_DRIVER_CAPABILITIES`控制容器挂载哪些驱动库，`graphics`用于Vulkan/OpenGL/EGL，`compute`用于CUDA。变量需要参与容器创建/驱动挂载；已经运行的容器中仅修改shell环境，不会自动把缺失的宿主库挂进来。

本地闭环所需配置是：**支持图形API的非MIG GPU分配＋启动容器时开放compute/utility/graphics（或all）并挂载匹配宿主驱动的库和ICD**。不能通过pip包更新或CUDA 803的`LD_LIBRARY_PATH`修正来替代这两项。这里没有重配/关闭宿主MIG，没有重启容器，也没有提交SCO任务。
