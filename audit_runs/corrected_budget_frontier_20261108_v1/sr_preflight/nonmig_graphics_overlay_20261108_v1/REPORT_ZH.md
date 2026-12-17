# 非MIG整卡与项目内图形库：渲染恢复

2026-11-08。用户调整GPU分配后，实际检查为整张`NVIDIA H100 80GB HBM3`、81559MiB、`MIG Disabled`、驱动580.95.05；GPU UUID为`GPU-b8a2fd37-e037-df7b-a003-663aff47e3cb`。

整卡上的第一次原环境测试仍找不到`libGLX_nvidia.so.0`，CUDA通过、渲染失败，见[原环境结果](../nonmig_20261108_v1/renderer/result.json)。随后在项目目录准备匹配版本的用户态图形库，显式配置Vulkan/EGL ICD及库搜索路径，重新测试全部通过：

| 测试 | 结果 |
|---|---|
| CUDA张量运算 | 通过 |
| 原版RoboTwin自检 | 通过，打印`Render Well` |
| 最小SAPIEN相机 | 通过，实际执行take_picture，得到64×64×4有限值图像 |
| NVIDIA GLX/EGL动态库加载 | 均通过 |

证据：[机器可读结果](renderer/result.json)、[原版RoboTwin日志](renderer/original.log)、[相机日志](renderer/instrumented.log)、[库加载与设备信息](VISIBILITY.json)。日志中有旧Vulkan loader不认识部分扩展名称的warning；两条测试均完成并退出0，未将warning当作失败，也未忽略实际渲染异常。

图形库来自[NVIDIA官方580.95.05包](https://download.nvidia.com/XFree86/Linux-x86_64/580.95.05/)，下载的`NVIDIA-Linux-x86_64-580.95.05-no-compat32.run`已核对官方SHA256：`482130b27454864f3873729debbffa9e317badd1c56271dd811219c2385da575`。仅提取用户态库并建立SONAME链接；没有执行nvidia-installer、安装内核驱动、重启容器或修改系统库。默认extract-only包装器的tar提取未完整成功，最终采用流式读取同一已校验归档、仅写普通图形库文件的方式生成独立overlay；测试没有使用不完整提取目录。原始文件哈希与来源记录位于`data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/graphics_overlay/PROVENANCE.json`。

后续本地RoboTwin工作进程在原有依赖环境之外加载：

```bash
source /data/code/FastWAM/data/robotwin_h64_assets/nvidia_graphics_580_95_05_local_v1/env.sh
```

需保留既有NumPy1.26/SAPIEN/CuRobo依赖路径和libffi配置；本次完整可复现命令见[run.sh](run.sh)。库overlay匹配当前580.95.05宿主驱动，不能无条件用于其他驱动版本。

结论更新：MIG限制已由用户切换整卡解决，缺少图形库已通过项目内overlay解决。因此并非只能重建容器；容器内显式加载匹配的用户态图形库也是本次实测成功的办法。原有“当前环境不能渲染”结论已被此次成功结果替代。

这次测试没有加载WAM、执行机器人策略动作或产生SR episode。渲染阻塞解除，后续候选仍为weighted124与terminal97，需按固定场景、指令、噪声及运行时校验进行闭环。
