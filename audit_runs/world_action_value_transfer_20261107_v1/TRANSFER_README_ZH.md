# FastWAM 世界—动作价值迁移包

本包整理 `world_action_value_probe_20261107_v1` 的八状态 GPU 烟测及 `world_action_value_pipeline_20261107_v1` 的方法、接口和证据设计。当前包适合迁移到另一台服务器继续实验；不含模型权重、Python 虚拟环境或模拟器运行资产。

另包含仓库当前 `src/`、`configs/`、`scripts/`、`experiments/`、`tests/`、`docs/`、`README*` 和 `pyproject.toml`，供后续 ACS 与动态预算开发。排除了字节码缓存、日志和编译产物。数据仅纳入当前 smoke 八状态和单独选定的小型动态预算 development/test 集。

## 内容和大小

- `staging/audit_runs/world_action_value_probe_20261107_v1/`：八个小型输入 NPZ、两档 schedule、协议、实验代码、验证和审核记录。
- `staging/audit_runs/world_action_value_pipeline_20261107_v1/`：管线、信号、runtime 设计、报告及验证证据。
- `staging/audit_runs/action_residual_acs_20261019_v1/`：被实际运行导入的 ACS frozen source/configs、runtime、manifest 和必要代码入口；不含 attempts、日志、历史输出或虚拟环境。
- `staging/audit_runs/global_dynamic_cache_20261025_v1/online_runtime.py`、`dynamic_budget_value_20261103_v1/runtime_features.py`、`world_read_diagnostic_20261020_v1/attention_probe.py`：MANIFEST 声明的执行依赖。
- `staging/audit_runs/world_action_model_20261107_v1/`：原探针关联的 cohort 和 schedules。
- `staging/audit_runs/dynamic_budget_value_20261103_v1/`：后续动态预算代码、协议、schedule 和 development/test 小数据集；另有 alternative directions、control value budget、cache repair 的选定中文报告。
- `staging/audit_runs/world_action_value_transfer_20261107_v1/upload_aoss.py`：显式 `--upload` 才写对象存储、上传后全量 SHA 回读的工具；不包含配置和凭据。顶层 `PREPARATION_ENVIRONMENT.json` / `WORKER_DEPENDENCIES.json` 记录已观察到的环境版本及 worker 实际导入路径顺序。

清单及逐文件 SHA-256 在 `PACKAGE_CONTENTS.json`。构建器从 probe 的 141 项 MANIFEST 自动收集文件，并逐项校验原始哈希；另含三份动态预算小型报告/开发集。**manifest 闭包只对当前八状态 smoke 的 141 项成立**，不涵盖历史实验的全部输入和环境。小型 prototype 仅供后续 ACS 分析参考，不是此 smoke 的加载依赖。

## 运行依赖与迁移

封存的 `worker.sh`、`model_io.load_model` 和 manifest 有严格限制：路径固定 `/data/code/FastWAM`、`/share/L202500128/ckpt/MemoryWAM/models`，`.venv` 作为优先环境；GPU 必须恰为一张 H100，cuDNN 必须精确为 90701 (9.7.1)。这不是任意 GPU 上的可移植 smoke。原样复现优先使用原始容器镜像并确保能从其 registry 拉取，再将本包 `staging/` 解压/覆盖到目标机 `/data/code/FastWAM/`，并提供 `EXTERNAL_ASSETS.json` 中固定路径对应的模型、prototype、stats、runtime 依赖目录。这样仍不要求使用 SCO 提交；在普通服务器通过 `bash audit_runs/world_action_value_transfer_20261107_v1/run_local.sh attempt_local` 可启动同一 worker，但启动前须确保资产和环境路径完整。`run_local.sh` 会先运行只读 `check_env.py` 环境门禁。

冻结 `loader.py` 开启 `redirect_common_files=true`，所以运行不仅需要 12,041,813,092-byte 主 checkpoint，也需要共享 T5 encoder (11.36 GB)、Wan2.2 VAE (1.41 GB) 和四个 tokenizer 文件。`EXTERNAL_ASSETS.json` 列出固定路径和可得大小。主 checkpoint、share 权重、tokenizer 和三个 RobotWin runtime dependency 目录在原环境路径存在（本任务只确认文件存在/大小，没有读取或重算大权重哈希）。主 checkpoint 期望 SHA、stats SHA 来自冻结 manifest；T5/VAE/tokenizer 未在所选 manifest 记录 SHA，应从可信内部来源迁移并补记哈希。stats 和 1.41 MB prototype 已包含在包内。没有核实这些大资产的公开下载 URL；目标端不能假设通过包内命令自动下载。所需原始容器镜像标识记录于外部清单，普通服务器可以不使用 SCO，但须具备该镜像或重建兼容环境的能力。

若目标 GPU 或软件栈不满足 H100/cuDNN 门禁，需新建经过审查的派生运行配置和 manifest，不能静默绕过检查或宣称与封存烟测等价。模型加载代码从冻结 execution manifest 取绝对资产路径；改为配置路径需要新的派生代码/manifest 和哈希。

**GPU 环境**：使用已验证兼容目标机器驱动的 PyTorch/CUDA 环境。遇到 CUDA error 803 且 `nvidia-smi` 可见 GPU 时，在 Python 启动前优先系统 host-driver 库：

```bash
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

现有冻结提交脚本包含原集群 profile、workspace、存储和 job 参数，不建议在新机器直接使用。准备移植 launcher 后，确认 Python 包、GPU、外部资产路径和八个输入文件，再运行 smoke；不要以提交旧集群 job 的命令作为迁移运行命令。

## 复现本地包

在原 FastWAM 仓库根目录运行：

```bash
python audit_runs/world_action_value_transfer_20261107_v1/build_package.py
```

构建器重建独占 `staging/`，输出 `PACKAGE_CONTENTS.json`、`LOCAL_PACKAGE_CHECK.json` 和 `FastWAM_world_action_value_transfer_20261107_v1.tar.gz`。解压归档时 `staging/` 下内容是可铺到 FastWAM 仓库根的目录树；先核对 `LOCAL_PACKAGE_CHECK.json` 里的归档 SHA，再按文件清单校验。打包不包含密钥、token、`.aws`/`.sco` 配置、日志凭据、12 GB 主 checkpoint、`.venv` 或编译缓存。

## 证据索引

- `staging/audit_runs/world_action_value_probe_20261107_v1/REVIEW.json`、`LOCAL_VALIDATION.json`、`LOCAL_TESTS_RUNTIME.json`：八状态烟测设计与本地检查结果。
- `staging/audit_runs/world_action_value_pipeline_20261107_v1/REPORT_ZH.md`、`EVIDENCE_AND_EXPERIMENTS.json`：方法、阶段接口和证据约束。
- `staging/audit_runs/world_action_value_probe_20261107_v1/SCHEDULES.json`：实验的两档预算 schedule。

该迁移包证明被选中的源代码和小型输入已整理并哈希封存；它本身不证明目标机器环境完整或可直接执行。权重是否另行迁移由任务负责人单独确定。
