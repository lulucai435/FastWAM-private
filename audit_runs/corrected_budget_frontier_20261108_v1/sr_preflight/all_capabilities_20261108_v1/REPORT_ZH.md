# 显式设置all后的渲染复测

2026-11-08，按用户要求，在获准访问GPU的执行环境中运行[run.sh](run.sh)，在启动所有Python测试前显式设置`NVIDIA_DRIVER_CAPABILITIES=all`。没有改动驱动、宿主GPU/MIG配置或容器挂载，没有提交SCO。

| 检查 | 实际结果 |
|---|---|
| 环境变量 | 父进程与测试子进程均为`all` |
| 进程身份 | 当前容器内euid=0；不代表拥有宿主机管理权限 |
| CUDA张量运算 | 通过 |
| RoboTwin原始渲染自检 | 失败；脚本捕获异常后退出0，但打印Render Error |
| 最小SAPIEN renderer | 失败，退出1 |
| 系统库目录访问 | `/lib/x86_64-linux-gnu`、`/usr/lib/x86_64-linux-gnu`及Vulkan ICD目录可枚举，没有EACCES |
| 动态库加载 | `libcuda.so.1`和`libnvidia-ml.so.1`可加载；`libGLX_nvidia.so.0`和`libEGL_nvidia.so.0`报No such file or directory |
| GPU分配 | `nvidia-smi -L`仍显示H100下的MIG 3g.40gb实例 |

证据：[VISIBILITY.json](VISIBILITY.json)、[测试环境](renderer/inventory.json)、[结果](renderer/result.json)、[完整渲染异常](renderer/instrumented.log)。

结论应限定为：**当前容器/进程没有可加载的NVIDIA图形驱动**。本次没有检查宿主机文件系统，因此不能说宿主机没有安装，也不能排除平台的设备权限或挂载策略造成这种不可见。已观察到的直接失败是找不到图形库，不是普通系统库目录的读取权限拒绝。

NVIDIA的[容器文档](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)说明，driver capabilities控制运行时挂载的驱动组件。本次在已运行容器的shell里修改环境变量，不等于修改容器创建时的驱动挂载配置；实测也没有使库出现。要检验创建容器时设置`all`的效果，需要由该容器的启动/资源配置层应用此参数。

此外，[NVIDIA MIG限制](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/deployment-considerations.html)说明H100 MIG不支持图形API；当前3g.40gb计算实例也不会因为环境变量变为all就获得Vulkan支持。支持图形的GPU分配和图形驱动挂载是两个条件，不能把补一个环境变量视为已经满足两者。
