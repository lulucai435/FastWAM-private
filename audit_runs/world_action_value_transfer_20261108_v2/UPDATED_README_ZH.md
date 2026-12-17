# FastWAM 世界—动作价值探针 v2 迁移包

## 运行状态

v2 已封存，运行快照位于 `staging/audit_runs/world_action_value_probe_20261108_v2/MANIFEST.json`，共 150 项。封存源码通过 4 项 CPU runtime tests 和 3 项独立 CPU/static review。GPU 数值门禁尚待作业 `pt-78zszn9g` 验证（2026-11-08 14:54+08 创建，当前平台状态 CREATING）；CPU 证据不代表 H100 上的 compiled/CUDA Graph exact on/off 检查已通过。

v1 作业 `pt-g56btnyo` 失败于 compiled probe on/off exact equality，0/8 状态完成。v2 保留相同的 8 个已暴露开发状态、原 noise seeds 和 exchange1/global50 两档预算；修复方案使用同一 compiled `main_prefix`，把 probe 放到独立 callable/graph。固定预算 probe on/off 必须 exact equality，不能放宽此门禁。v1 失败 receipt、原始 `FAILED.json` 和 `NUMERICAL_GATES.json` 的哈希均纳入 v2 manifest。

## 资源与依赖

目标运行配置：Loop profile `loop`，workspace `share-space-01e`，pool `computing-cluster-01e-02`，1 worker、1 GPU、8 CPU、128 GiB、spot、平台重试 0、运行上限 7200 秒。worker 必须实测为一张 H100，且 PyTorch CUDA 可用、cuDNN 版本为 90701 (9.7.1)。固定镜像标识、已记录环境版本和 worker 依赖见同目录 `PREPARATION_ENVIRONMENT.json`、`WORKER_DEPENDENCIES.json`。

包不含大模型权重、虚拟环境、模拟器运行资产或密钥。八状态输入、RobotWin 数据统计文件和 optional query prototype 已随包提供并由清单校验。运行前仍需从授权位置提供 `EXTERNAL_ASSETS.json` 中未打包的 RoboTwin checkpoint、T5/VAE/tokenizer 共享权重和 tokenizer 文件、外部 runtime dependency overlays，以及兼容容器环境的 `.venv`（含 cuDNN 9.7.1）。checkpoint 与已打包 stats 按相应 manifest SHA 校验；外部大权重必须另行安全传输。

## 解包与安装

在目标机把归档复制到临时目录。先将归档 SHA-256 与本包目录下 `LOCAL_PACKAGE_CHECK.json` 的 `archive_sha256` 核对，然后展开并将 `staging/` 铺到 `/data/code/FastWAM/`：

```bash
sha256sum FastWAM_world_action_value_transfer_20261108_v2.tar.gz
# 将上面的值与 LOCAL_PACKAGE_CHECK.json 中的 archive_sha256 比较
mkdir -p /tmp/fastwam_world_action_value_v2
tar -xzf FastWAM_world_action_value_transfer_20261108_v2.tar.gz -C /tmp/fastwam_world_action_value_v2
cp -a /tmp/fastwam_world_action_value_v2/FastWAM_world_action_value_transfer_20261108_v2/staging/. /data/code/FastWAM/
```

安装后先核对 `audit_runs/world_action_value_probe_20261108_v2/MANIFEST.json` 中路径和 SHA；归档的 `PACKAGE_CONTENTS.json` 也包含逐文件大小与 SHA-256。部署时保留 `/data/code/FastWAM` 路径，因为 frozen manifest、worker 和外部资产路径按此位置固定。

确认 checkpoint、数据集 stats、模型共有文件、tokenizer 与三个 RobotWin runtime overlay 均位于 `EXTERNAL_ASSETS.json` 的路径。共享模型目录需挂载到 `/share/L202500128/ckpt/MemoryWAM/models`；RobotWin 资产和 overlays 需放在 `/data/code/FastWAM/data/robotwin_h64_assets` 下。随后运行 CPU 证据复核：

```bash
cd /data/code/FastWAM/audit_runs/world_action_value_probe_20261108_v2
/data/code/FastWAM/.venv/bin/python -m unittest -v test_probe_runtime
/data/code/FastWAM/.venv/bin/python review_smoke.py
```

## 运行 v2 GPU smoke

在满足上述资产和 H100/cuDNN 门禁的目标机运行 v2 transfer launcher：

```bash
cd /data/code/FastWAM
audit_runs/world_action_value_transfer_20261108_v2/run_local.sh attempt_v2_gpu
```

launcher 会按 worker 相同顺序配置 cuDNN 与 host driver 库路径、三个依赖 overlay 和 v2 `PYTHONPATH`，再检查 GPU、PyTorch CUDA、H100、cuDNN 和 NumPy 1.26 overlay，最后执行同一个 v2 `worker.sh`。遇到 CUDA error 803 时，需先检查 host driver `libcuda.so` 是否优先于 CUDA compat 路径。此入口在本地运行，不调用 SCO，也不会提交远端作业。

封存后不可改动 v2 probe 源码、输入或协议；任何修改都需要新运行目录和新 manifest。迁移包的 `staging/audit_runs/world_action_value_probe_20261108_v2/` 是唯一 v2 运行入口，不要启动 v1 worker。包内不含密钥、token、`.aws`/`.sco` 配置、12 GB checkpoint、`.venv` 或编译缓存。
