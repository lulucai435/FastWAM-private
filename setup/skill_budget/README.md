# 空白机器准备 FastWAM 技能预算 V2

目标为 Linux x86_64。先用有私库访问权限的 GitHub 账号克隆 main。不要用 Windows 解压下载的 ZIP 代替 Git 克隆，代码里有相对符号链接。安装和下载不需要 GPU。仿真需要支持 BF16 的 NVIDIA GPU、驱动、Vulkan 图形支持和 CUDA 12.8 开发工具链。下面两条路线任选其一。

## 路线一　Docker

宿主机应有 Git、Docker、NVIDIA 驱动和 NVIDIA Container Toolkit。以下命令在仓库根目录执行。Dockerfile 不打包代码或凭据，代码只读挂载，工作目录单独持久化。先根据磁盘位置修改 FW_HOME。初次全量准备包含约 119 GB 下载，解压后仍保留原始归档，另需环境、缓存和输出空间，建议至少预留 350 GB 并先检查磁盘。这个容量是建议值，实际占用随环境变化。

```bash
git clone --branch main https://github.com/lulucai435/FastWAM-private.git
cd FastWAM-private
export FW_HOME="$HOME/fastwam-v2"
mkdir -p "$FW_HOME"
docker build -t fastwam-v2 setup/skill_budget
fw() {
  docker run --rm --gpus device=0 --shm-size=8g \
    -v "$PWD:/repo:ro" -v "$FW_HOME:/work" fastwam-v2 "$@"
}
fw plan
fw all
fw check
fw smoke handover_mic
```

默认容器用户是 root。容器路径固定为 /repo 和 /work。同一个工作目录不要与下方原生安装混用。容器必须能访问 NVIDIA 的 Vulkan ICD，只有 nvidia-smi 可用还不足以渲染。

## 路线二　原生 Linux

示例以 Ubuntu 22.04 为例。另行安装与主机匹配的 NVIDIA 驱动及 CUDA 12.8 Toolkit，并确认 nvcc 在 PATH 中。安装脚本不会更换系统驱动，未安装 uv 时使用 python3 的独立引导环境。

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates python3 python3-venv build-essential ffmpeg \
  libgl1 libegl1 libglvnd0 libvulkan1 vulkan-tools libx11-6 libxext6 libxrender1 \
  libxrandr2 libxi6 libxinerama1 libxcursor1 libsm6 libglib2.0-0 libgomp1 libglu1-mesa libusb-1.0-0
git clone --branch main https://github.com/lulucai435/FastWAM-private.git
cd FastWAM-private
export FW_HOME="$HOME/fastwam-v2"
export CUDA_VISIBLE_DEVICES=0
fw() { bash setup/skill_budget/setup.sh "$@"; }
fw plan
fw all
fw check
fw smoke handover_mic
```

每次打开新终端需要重新设置环境变量和 fw 函数。FW_HOME 使用独立绝对路径，避免放入 Git 仓库。两条路线均可用下列子命令。

## 按需准备

| 命令 | 作用 |
|---|---|
| `fw plan` | 查看全量下载文件及字节数，不下载 |
| `fw all` | 安装环境，下载评测权重、仿真资产和全部示范，解压并执行 CPU 检查，完成后停止 |
| `fw eval` | 仅安装和准备闭环评测，约 39.76 GB 模型及仿真输入，不下载示范 |
| `fw env` | 独立 CPython 3.10、191 个锁定包、SAPIEN 和 MPlib 补丁、cuRobo v0.7.8 源码 |
| `fw models` | FastWAM 三相机发布权重、归一化统计、Wan VAE、UMT5 编码器与分词器 |
| `fw simulator` | 下载并解压场景物体、机器人本体和背景素材 |
| `fw dataset` | 单独下载和解压示范。用新版本 Python 3.10 及以上，含 tarfile.data_filter |
| `fw check-data` | 需要先安装环境，读取首尾示范动作表和三路视频首帧 |
| `fw dit` | 可选下载原始 Wan2.2-TI2V-5B 三个 DiT 分片，另约 20 GB。V2 使用发布检查点且 skip_dit_load_from_pretrain 为真 |
| `fw verify` | 重算全量模式 21 个下载文件的 SHA-256，检查解压目录和数据集元数据 |
| `fw prepare` | 分步安装 env、models、simulator 后生成本机运行目录并做 CPU 配对测试 |
| `fw check` | 检查可见 GPU、cuDNN、Vulkan 渲染、cuRobo 导入、策略导入和任务构造，首次会编译 CUDA 扩展 |
| `fw smoke handover_mic` | 真实执行该任务第 100 号独立初态的七组闭环，可能需要较长时间。已完成的组会复用 |
| `fw run` | 显式启动本机单 GPU 长测，共 70 条独立检查和 7,000 条正式轨迹。先完成 smoke，勿在同一目录同时运行多个实例 |
| `fw report` | 重算本地进度，仅读取 FW_HOME 下的结果 |

## 文件和复现边界

- 权重和资产版本、官方地址、文件大小及 SHA-256 见 [assets.json](assets.json)。FastWAM 发布权重和示范来自 yuanty，仿真资产来自 TianxingChen，模型组件来自 Wan-AI 和 DiffSynth-Studio。脚本通过 HTTPS 下载，支持续传。已存在的文件会校验，损坏时请将报错指向的文件移到别处再重试。网络中断可重复执行原命令。中断解压留下的 .extract-* 临时目录不会覆盖正式目录，重试前检查剩余容量。
- 发布权重和统计在 `$FW_HOME/inputs/release`，辅助模型在 `inputs/models`，仿真资产在 `inputs/extracted_simulator`。示范路径为 `$FW_HOME/inputs/extracted_dataset/robotwin2.0`，共 27,500 条。离线研究时将数据加载器的 dataset_dirs 指向此处。这里配置的是 V2 推理和数据读取环境，不包含分布式训练栈。
- 仿真器的本体 YAML 和本机配置自动生成在 `$FW_HOME/local`。V2 本机副本允许一张支持 BF16 的 GPU，保留 cuDNN 9.7.1 及各预算数值检查。没有沿用旧机器的编译缓存。不同 GPU 的成功率和延迟应重新配对复核。更换代码版本、机器、路径或驱动后建议新建工作目录，保留旧结果。
- 本机结果在 `$FW_HOME/local/skill_budget_v2_20261217`，日志在 `$FW_HOME/logs`。这里没有 SCO 凭据，不会提交远端任务。原始实验说明见 [V2 运行记录](../../audit_runs/skill_budget_v2_20261217/README_ZH.md)。
- 仅测试下载及解压逻辑可运行 `python3 -B setup/skill_budget/test_setup.py`。不联网，使用合成分卷。安装和 CPU 检查通过后，必须在目标机器上跑 check 与 smoke 才能确认端到端可用。
