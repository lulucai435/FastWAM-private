# FastWAM V2 换机指南｜按机器现状选择下载内容

**要复现技能动态预算的闭环实验，优先选 `fw eval`。** 它准备约 39.76 GB 的权重和仿真资产。仓库已经提供共享相似度表和六档执行表，跑这轮评测可以跳过 79.09 GB 的示范数据。只有要分析示范、重新标定或另做训练时，才需要考虑这批数据。

## 1. 先选目标

下表容量是从零开始下载的文件大小，按十进制 GB 计算。没有计入 Python 依赖、容器镜像、解压目录和运行结果。命令中的 `fw` 在第 3 节定义。

| 这台机器要做什么 | 需要的操作 | 预计新增下载 |
|---|---|---:|
| 读代码、核对技能窗口规则 | 克隆仓库，执行第 2 节的 CPU 测试 | 无模型或数据下载 |
| 只做 V2 闭环评测 | `fw eval`，然后按第 5 节验证 | 39.76 GB |
| 同时做闭环评测和示范分析 | `fw all`，然后按第 5 节验证 | 118.85 GB |
| 只分析官方示范 | 依次执行 `fw env`、`fw dataset`、`fw check-data` | 79.09 GB |
| 只替有 GPU 的服务器下载文件 | 按需执行 `fw models`、`fw simulator`、`fw dataset`，再按第 4 节迁移 | 按选项计算 |
| 已有部分权重或共享数据盘 | 先看第 4 节，确认目录再运行命令 | 只补缺失文件 |

**示范和仿真资产是两套东西。** 示范是录好的动作与视频。闭环评测需要物体、机器人本体和场景素材，用来实时渲染并执行新动作。只有示范数据无法启动仿真。

## 2. 克隆仓库和检查机器

朋友需要用已获私库访问权限的 GitHub 账号登录。以下示例使用 Bash 和 Linux x86_64。保留仓库内的符号链接，请用 Git 克隆。已有仓库时进入对应目录并确认分支，无需重复克隆。

```bash
git clone --branch main https://github.com/lulucai435/FastWAM-private.git
cd FastWAM-private
git remote get-url origin
git log -1 --oneline
export FW_HOME="$HOME/fastwam-v2"    # 可换成大容量磁盘上的独立绝对路径
mkdir -p "$FW_HOME"
df -h "$FW_HOME"
```

有 Python 3.10 或更高版本即可在仓库根目录离线检查规则，无需 GPU、权重或示范。

```bash
python3 -B audit_runs/skill_budget_v2_20261217/test_windows.py
```

预期输出 `10 task window checks passed`。这一步只验证规则逻辑。若只阅读代码，做到这里即可。

准备跑仿真时先检查下列项目。普通笔记本或无 GPU 的机器可以先下载和校验文件，再将输入交给 GPU 服务器。

| 检查项 | 怎么看 | 缺少时怎么办 |
|---|---|---|
| GPU 和驱动 | `nvidia-smi` | 由机器管理员准备 NVIDIA 驱动。脚本不会替换驱动 |
| 开发工具链 | 原生运行用 `nvcc --version` | 原生路线需要 CUDA 12.8 Toolkit。容器路线由镜像提供编译工具 |
| 仿真图形支持 | `vulkaninfo --summary` 中查看 NVIDIA 设备 | 确认 NVIDIA Vulkan ICD 和图形权限。仅能运行 nvidia-smi 仍可能无法渲染 |
| 容器条件 | `docker info`，确认可用 NVIDIA Container Toolkit | 无 Docker 或无权限时选原生路线 |
| 可写磁盘 | `df -h "$FW_HOME"` | 全量安装建议预留至少 350 GB，再按结果规模留余量。下载归档与解压文件会同时保留 |

模型不限定 H100。本机运行副本要求仅暴露一张支持 BF16 的 NVIDIA GPU，保留 cuDNN 9.7.1 和数值校验。显存是否足够以目标机器的实际试跑为准。

## 3. 选一种环境，先定义命令

以下两条路线任选一种。后续命令都从仓库根目录执行。重新开终端时，需要恢复同一个 `FW_HOME` 并重新定义所选路线的 `fw` 函数。原生和容器使用不同的工作目录，以免混用虚拟环境和本机绝对路径。

### A. 已有 Linux 服务器或集群容器

若系统依赖已备齐，跳过 apt 步骤。以下为 Ubuntu 22.04 示例，未安装系统包且没有管理员权限时，请让管理员提供依赖或选路线 B。

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates python3 python3-venv build-essential ffmpeg \
  libgl1 libegl1 libglvnd0 libvulkan1 vulkan-tools libx11-6 libxext6 libxrender1 \
  libxrandr2 libxi6 libxinerama1 libxcursor1 libsm6 libglib2.0-0 libgomp1 libglu1-mesa libusb-1.0-0
```

```bash
# 调度器已经分配单卡时，保留原来的 CUDA_VISIBLE_DEVICES。
# 自管多卡机可以先执行 export CUDA_VISIBLE_DEVICES=0
fw() { bash setup/skill_budget/setup.sh "$@"; }
fw help
```

脚本使用 `$FW_HOME/venv`，不会沿用当前已激活的 Conda 或 venv。首次安装会准备 uv、Python 3.10.19、锁定的 Python 包和 cuRobo v0.7.8，按原实验给 SAPIEN 与 MPlib 应用两处补丁。仅下载时可用 python3、curl 和 cat，解压示范需要带 `tarfile.data_filter` 的 Python，版本不满足时先执行 `fw env`。

### B. 已有 Docker 和 GPU 容器权限

```bash
docker build -t fastwam-v2 setup/skill_budget
fw() {
  docker run --rm --gpus device=0 --shm-size=8g \
    -v "$PWD:/repo:ro" -v "$FW_HOME:/work" fastwam-v2 "$@"
}
fw help
```

镜像提供系统工具。首次运行仍需用第 4 节的命令准备 Python 环境和输入。容器内的仓库和可写目录固定为 `/repo`、`/work`，文件由默认容器用户 root 写入。若选其他卡，请修改 `device=0`。容器只可见已挂载的文件，指向宿主机其他绝对路径的软链接可能失效。

## 4. 决定具体下载什么

### 文件清单

以下路径相对于 `$FW_HOME/inputs/`。精确版本、单文件大小、官方下载地址与 SHA-256 见 [assets.json](assets.json)。`fw plan` 只打印全量模式的 21 个输入文件，**不会探测本机是否已经下载**。

| 输入 | 文件与目录 | 体积 | 何时需要 |
|---|---|---:|---|
| FastWAM 发布模型 | `release/robotwin_uncond_3cam_384.pt` 和同目录的 `robotwin_uncond_3cam_384_dataset_stats.json` | 12.04 GB | 闭环评测必需，统计文件需与权重配套 |
| Wan 与文本组件 | `models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/` 下的 UMT5 编码器和 Wan2.2 VAE，以及 `models/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/` 下的四个分词器文件 | 12.79 GB | 闭环评测必需。只有上面一个 .pt 文件还不够 |
| RoboTwin 场景 | `simulator/` 下的 `background_texture.zip`、`embodiments.zip`、`objects.zip` | 14.93 GB | 当前脚本按三件套准备仿真，Clean 也按此执行 |
| 示范数据 | `dataset/` 下的 `robotwin2.0.tar.gz.part-00` 至 `part-07`、统计和 README | 79.09 GB | 27,500 条示范。只做闭环可跳过 |
| 原始 Wan DiT | `models/Wan-AI/Wan2.2-TI2V-5B/` 下三个权重分片 | 20.00 GB | 仅其他需要原始 DiT 的配置执行 `fw dit`。V2 已从发布模型加载，`eval` 和 `all` 均跳过 |

### 情况一　机器上没有任何实验文件

以下命令按目标选一行即可。准备结束后会停下，不会自动提交 SCO 或启动正式评测。

```bash
fw eval     # 推荐给只跑 V2 的同学
# fw all    # 如果还需要示范数据，改用这一行
```

### 情况二　已经有一些权重或压缩包

先把对应文件按上表放入 `$FW_HOME/inputs/`。可以从另一台机器复制目录，保留原始文件名和子目录。已有完整文件会做 SHA-256 校验，通过后跳过。缺少的文件才下载。脚本只检查指定目录，不会自动搜索 Hugging Face 缓存或其他用户的文件。

如果要在下载前看还缺什么，以下可选检查只读文件大小，不联网、不修改文件。仅核对大小不能替代 SHA-256 校验。

```bash
python3 - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["FW_HOME"]) / "inputs"
catalog = json.loads(Path("setup/skill_budget/assets.json").read_text())
missing = {}
for name, meta in catalog.items():
    path = root / name
    if not path.is_file():
        print("缺少", name)
        group = meta["group"]
        missing[group] = missing.get(group, 0) + meta["size"]
    elif path.stat().st_size != meta["size"]:
        print("大小不符，请核对版本", name)
for group, size in missing.items():
    print(group, "缺少约", round(size / 1e9, 2), "GB")
PY
```

放好后按需执行 `fw eval` 或 `fw all`。如果已经做过 `fw eval`，后来又要示范，只需补跑 `fw dataset` 和 `fw check-data`。只补模型用 `fw models`，只补仿真素材用 `fw simulator`。这两个分步命令不安装 Python 环境，也不会生成本机运行目录。

### 情况三　共享盘只有解压好的数据，没有原始归档

这时直接执行 `fw all` 或 `fw eval` 仍会检查对应归档，缺失时会重新下载。若已确认解压内容来自相同版本，可跳过相应下载命令，按下面的方式复用。示例为原生 Linux，先将示例路径改成实际位置。

```bash
mkdir -p "$FW_HOME/inputs"
# 仅在对应目标路径不存在时创建。目标目录内必须直接包含 objects、embodiments、background_texture。
ln -s /shared/robotwin/extracted_simulator "$FW_HOME/inputs/extracted_simulator"
# 可选，只有需要分析示范时才做。目标目录内应有 robotwin2.0/meta/info.json。
ln -s /shared/robotwin/extracted_dataset "$FW_HOME/inputs/extracted_dataset"

fw env
fw models        # 已有同版模型文件时会校验后跳过
fw prepare       # 直接用解压后的仿真素材生成本机运行目录
# fw check-data  # 只在已提供示范目录时执行
```

若只复用示范而没有仿真资产，只需准备 `extracted_dataset`，然后运行 `fw eval` 和 `fw check-data`。Docker 用户可将实际共享目录分别只读挂载到 `/work/inputs/extracted_simulator` 和 `/work/inputs/extracted_dataset`，不需要在容器内创建指向宿主机的软链接。

### 情况四　服务器不能联网

可以从联网机器拷贝完整的 `inputs/` 目录，或按情况三复用解压目录。不要直接拷贝别的机器的 venv、编译缓存或 `local/`。首次安装环境仍需访问 Python 软件源、PyTorch、GitHub 等服务。当前仓库没有包含离线依赖包，完全隔离的机器还需管理员提供可用镜像或软件源。

## 5. 验收并开始实验

| 验收命令 | 通过条件 |
|---|---|
| `fw prepare` | 本机配置生成，10 个窗口测试及 70 条模拟记录的配对与续跑检查通过。`eval` 和 `all` 已包含这一步 |
| `fw check` | GPU、cuDNN、Vulkan 渲染、cuRobo、策略导入和 10 个任务构造通过。首次可能需要在本机编译 CUDA 扩展 |
| `fw smoke handover_mic` | 在独立检查初态 100 上跑完七组真实闭环，正常退出。任务失败也是有效实验结果，不能要求七组全成功 |
| `fw report` | 显示独立检查和正式评测进度。若从空目录只跑过上面一项，预期检查 7/70、正式 0/7000 |
| `fw check-data` | 仅用于示范数据。读取首尾两条动作表，并分别解码三个相机的视频首帧 |
| `fw verify` | 仅用于保留全部归档的 `all` 安装，重算 21 个输入的哈希并检查解压目录。只装评测或只保留解压文件时不要用它判断是否装好 |

```bash
fw check && fw smoke handover_mic && fw report
```

正式长测需要单独执行 `fw run`。单机脚本使用一张可见 GPU，先跑 70 条独立检查，再按触发条件进入 7,000 条正式评测。已校验的记录会复用。请勿在同一目录并发启动多份。输出位于 `$FW_HOME/local/skill_budget_v2_20261217/`，日志位于 `$FW_HOME/logs/`。该命令只在本机运行，不会接管原 SCO 作业。

## 6. 常见问题

- **下载被中断**　重复运行原命令，脚本会尝试从 .partial 续传。若报哈希或大小不符，先核对清单，将报错文件移到别处，再重新下载。不要覆盖共享盘上其他人的文件。
- **解压被中断**　检查磁盘余量和 .extract-* 临时目录。脚本保留归档，解压中间文件可能额外占用空间。若正式解压目录残缺，先移到别处再重试。
- **换了机器、驱动或仓库路径**　新建独立的 FW_HOME，复用 inputs。脚本会在 local 下生成本机 YAML 和运行配置。不同 GPU 的延迟与闭环结果应重新配对验证。
- **只想看研究背景和当前实现**　阅读 [研究设计](../../docs/skill_budget/SKILL_BUDGET_V2_ZH.md) 和 [V2 运行记录](../../audit_runs/skill_budget_v2_20261217/README_ZH.md)。本指南覆盖推理与数据读取，不包含分布式训练环境。
