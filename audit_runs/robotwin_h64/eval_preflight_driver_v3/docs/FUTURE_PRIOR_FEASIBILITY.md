# Previous-action prior：Experiment B 输入与时间对齐审计

更新：2026-09-20。**授权E16版Experiment B已完成并复核。全量 `pt-zoi68f2m` 于09-19 23:24:01 SUCCEEDED：36 episodes、408 plans、372 transitions、1488行seed residual；零重试。R_l2 rho=0.470561、task-demeaned=0.400126、AUROC=0.748277；任务内/MI/seed/drift/真正future错配对照均已审阅，支持本E16数据集的可靠性信号，但不宣称所有task有效或adaptive安全/加速。见第16节及全量RESULTS.md。以下保留E10输入限制、v1失败、v2实现核验和pilot的历史证据。**

这里的 B 指新提出的 future-residual reliability audit，不是旧报告中的 warm-start 对照实验。

以下“结论”至第15节按研究进程保留历史状态；当前交付与科学结论以第16节为准。

## 结论

旧 Experiment A 的 545 个 transition 足以恢复重规划端点的双摄像头图像、proprio、instruction、动作和 action-tail 标签；但**不足以完成需求规定的、与 E=10 严格对齐的原生未来视频 latent 比较**。

这是两个独立问题：

1. 原策略 E=10；训练视频每 4 个动作采样一帧，WanVideoVAE38 再将后续每 4 帧压成一个时间槽。原生未来槽覆盖至 +16、+32，没有 +10 槽。仅补录新 rollout 不能解决这一协议冲突。
2. 旧日志只在每次重规划保存无损双摄像头图像。中间图像在带相机文字标注的有损 MP4 中，不是可直接复原训练预处理输入的原始视频。

因此没有把第 +16 槽、孤立的 +10 单帧 latent、插值 latent 或重采样视频冒充所要求的 `z_GT(k+1)`，也没有生成虚构的 R、相关系数或图。

## 1. 原始数据逐项核验

独立脚本：[audit_future_prior_inputs.py](../experiments/libero/audit_future_prior_inputs.py)。

实际读取的数据：

- Pilot：`/share/L202500128/ckpt/FastWAM/audits/20260912_034314/audit`
- Expansion：`/share/L202500128/ckpt/FastWAM/audits/20260912_followup_v1/expansion`
- 对照表：[原 A_transitions.csv](../audit_runs/followup_20260912_v1/analysis/A_transitions.csv)

核验结果：

| 项目 | 结果 |
| --- | --- |
| suite / task / episode | 4 / 12 / 37；含 36 成功、1 失败 episode |
| Full baseline plans | 582；日志均为 cold-start sigma=1、Action NFE=10 |
| 完整 NPZ | 582/582；全部读取并检查字段、shape、dtype、有限值 |
| 连续 transition | 545；全部 E=10，env_step 差也为 10 |
| H / action dim / overlap | 32 / 7 / 22 |
| 实际执行动作 | 所有 chunk 均逐元素等于所记录 Full baseline 的执行前缀 |
| 重算 K=4 与 full-overlap 误差 | 与旧表的最大绝对差 **0.0** |
| K=4 mean / median | 0.0670976725 / 0.0318540037 |
| K=4 < 0.1 | 0.8954128440，即 89.5413% |

每份 NPZ 保存 `image_image`、`image_wrist_image`（各 256×256×3 uint8）、`raw_proprio`（8 float32）、`normalized_proprio`（1×8 float32）。每份 episode JSON 有 instruction、initial state、各次归一化动作、执行动作、初始噪声、schedule、实际执行数量。这里的 NRMSE 沿用 A：**归一化动作空间中的 RMSE**，不再除以当前 chunk 的幅度。

产物：

- [input_audit.json](../audit_runs/future_prior_feasibility_20260919/input_audit.json)：完整数据、任务和 episode 清单。
- [transition_inputs.csv](../audit_runs/future_prior_feasibility_20260919/transition_inputs.csv)：545 行；定位前后观测和 episode，包含复算的 K=4/full-overlap 标签。
- [input_sha256.json](../audit_runs/future_prior_feasibility_20260919/input_sha256.json)：原始 JSON、NPZ、配置和参考 CSV 的 SHA-256。

`transition_inputs.csv` 是输入索引，**不是**要求中的四种 probe seed 的 residual 结果表。未生成 `probe_seed` 或 `R_*` 假数据。

MP4 的来源实现见 [save_rollout_video](../experiments/libero/libero_utils.py#L59)：写文件前在两路相机图像上绘制文字。实际抽查 `libero_10/task0/ep0` 的第 0 帧：H.264/yuv420p，512×256，24 fps；与对应 NPZ 原图拼接结果相比，通道值平均绝对差为 2.593638（uint8 单位），83.0475% 通道值发生变化。这是单帧抽查，不是全部视频质量评估。录制循环 [run_single_episode](../experiments/libero/eval_libero_single.py#L776) 每次在执行动作前追加图像；MP4 的播放 fps 不能替代动作索引对齐。

输入清单未保存运行时 KV cache；若后续采用 offline replay，仍需按原观测、prompt 和 proprio 重建 KV。该次重建不等于在线部署时增加一次 prefill；在线探针应直接复用正常规划的 cache。

## 2. 精确视频 flow 参数化

实际来源：[WanContinuousFlowMatchScheduler.add_noise / training_target](../src/fastwam/models/wan22/schedulers/scheduler_continuous.py#L49)，调用点 [FastWAM.training_loss](../src/fastwam/models/wan22/fastwam.py#L522)。

```text
sigma = timestep / 1000
x_sigma = (1 - sigma) * z + sigma * epsilon
target_velocity = epsilon - z
```

因此在 sigma=1 / timestep=1000，`x=epsilon`，一步到干净端点的估计应为 `z_hat=epsilon-v_hat`。这不是多步 denoise 完成后的 RGB 预测。

已对**当前源码及 Experiment A 冻结源码**的真实 scheduler 做 CPU 数值测试：sigma=1 输入严格等于 epsilon；代入精确 target 后 `epsilon-target` 恢复 z。这个测试验证参数化和符号，**没有运行模型预测，也不是模型效果证据**。

## 3. 精确时间映射

两次运行保存的 `manager_config.yaml` / `followup_config.yaml` 均实际读取并核对了 `num_frames=33`、`global_sample_stride=1`、`action_video_freq_ratio=4`、`replan_steps=10`。对应训练配置为 [libero_2cam.yaml](../configs/data/libero_2cam.yaml#L28)。

[RobotVideoDataset](../src/fastwam/datasets/lerobot/robot_video_dataset.py#L64) 使用：

```text
video_sample_indices = range(0, 33, 4)
                     = [0,4,8,12,16,20,24,28,32]
```

[WanVideoVAE38](../src/fastwam/models/wan22/wan_video_vae.py#L1347) 的 temporal factor 为 4。实际编码在 [VideoVAE38_.encode](../src/fastwam/models/wan22/wan_video_vae.py#L1291)：先单独编码第 0 帧，再按 `1+4*(i-1):1+4*i` 编码后续组，并保留 causal encoder cache。

| 原生 latent 槽 | 本次编码新输入的动作偏移帧 | 最后需要的已实现状态 |
| --- | --- | --- |
| 0（观测） | 0 | +0 |
| 1（第一个未来槽） | +4, +8, +12, +16 | +16 |
| 2（第二个未来槽） | +20, +24, +28, +32 | +32 |

表中是新输入组，**不是宣称槽只依赖这四帧**；causal VAE 还携带前面的编码上下文。

在下一次重规划 +10 时，第一个未来槽需要的 +12/+16 尚未发生。即使离线拿到 +16 后的图像，它也不是 +10 的预测真值，会引入下一次重规划之后的信息。

单独 `VAE.encode(o[k+1])` 得到的是 VAE 第 0 槽约定的静态图像 latent，不是槽 1 的时序压缩表示。将 5 帧重采样至 [0,...,10]、重复帧、插值槽或移动 anchor 都会改变训练 cadence/conditioning，不能无说明地替代本实验。

严格的槽 1 真值应由训练预处理后的 `[o_k,o_(k+4),o_(k+8),o_(k+12),o_(k+16)]` 一起 VAE 编码，取 `[:,:,1:2]`。双摄像头排列、resize/crop、[-1,1] 归一化及 VAE scale 均需沿用训练路径；参见 [数据处理](../src/fastwam/datasets/lerobot/robot_video_dataset.py#L154) 和 [FastWAM._encode_video_latents](../src/fastwam/models/wan22/fastwam.py#L248)。

## 4. Cache 路径与已实现的独立探针

现有正常规划路径：

```text
FastWAM.infer_action
  -> _encode_input_image_latents_tensor
  -> encode_prompt / _append_proprio_to_context
  -> video_expert.prepare（当前观测 timestep=0）
  -> mot.prefill_video_cache_tensor（每层 observation K/V）
  -> _denoise_action_with_video_cache（Full Action NFE=10）
```

源码入口：[infer_action](../src/fastwam/models/wan22/fastwam.py#L1016)、[prefill_video_cache_tensor](../src/fastwam/models/wan22/mot.py#L474)、[Action cache consumer](../src/fastwam/models/wan22/fastwam.py#L703)。

后续补充实现（没有改变 E 或启动 rollout）：

1. `FastWAM.infer_action(..., return_video_probe_cache=True)` 在原来的动作生成循环**结束后**，导出该次规划已有的 observation KV、Video context、包含 proprio 的 context 和当前帧 latent。默认关闭，不增加 prefill 或 Action NFE。导出的张量拥有独立存储，避免下一次 compiled inference 覆盖。
2. [future_prior_probe.probe_native_future_slot](../experiments/libero/future_prior_probe.py) 仅 patchify 未来噪声槽，构造 timestep=1000 的调制和 temporal RoPE offset=1；每层用 Video expert 的未来 queries/KV 与已有 observation KV 混合 attention，经过 Video output head，输出 `noise-velocity`。不重算当前观测或 text/proprio embedding。
3. `fixed_probe_noise` 使用独立 CPU generator，预设四个 seed 为 `(0,1,2,3)`。相同 shape/seed 跨状态复用同一噪声，不修改全局 RNG。
4. `require_native_replan_alignment(10)` 明确报错；默认 cadence 下只有 E=16 可通过槽 1 对齐检查。低层探针输出只标注 `native_slot=1`，**不标注为下一次重规划的预测**，也不输出 residual。

`infer_joint` 会走联合视频计算，不能声称它满足“仅复用 KV、不重新算当前观测”的条件。探针没有把 action cache consumer 改个名字当 Video forward：使用的是 Video expert 的参数、调制和输出头。

实现所遵循的约束及后续运行要求：

- 保留同一次 Full planning 产生的每层 observation K/V，以及相同 prompt/proprio context；不改变 Action 采样或全局 RNG。
- 用 Video expert 的 query、当前未来槽 K/V 与缓存 observation K/V 混合 attention，逐层经过 Video block，再经过 Video output head。
- 未来槽使用 timestep=1000、正确 temporal RoPE offset=1，而不是 offset=0。
- **不能直接调用现有 `video_expert.prepare` 并仅传入一个未来槽**：[prepare](../src/fastwam/models/wan22/wan_video_dit.py#L640) 会将局部第 0 槽 timestep 强制设为 0；[get_freqs](../src/fastwam/models/wan22/wan_video_dit.py#L406) 也从时间位置 0 起算。
- 一整个未来时间槽不是一个空间 token。224×448 输入、VAE 空间下采样 16 后是 48×1×14×28；DiT patch 1×2×2 对应 98 个空间 tokens。
- `first_frame_causal` 允许未来查询观测，禁止当前观测查询未来，因此 observation cache 可复用。两个训练未来槽之间原本可互相 attention；单未来槽探针是需求指定的单槽查询，不能宣称它与完整两未来槽推理数值等价。
- 配置 `action_conditioned=false`：Video 探针带任务/当前状态条件，但并不直接以拟执行的动作 chunk 作为额外 Video 条件。

CPU 验证使用真实 `WanVideoDiT`、`MoT`、`ActionDiT` 和 `FastWAM.infer_action` 的小尺寸随机初始化模型，仅以固定 latent 替代预训练 VAE。四个 seed 均比较缓存未来输出与直接 `VideoDiT([observation,noise], timestep=1000)` 的未来输出；这是**一个观测槽＋一个未来槽**的等价性测试，不是完整两未来槽训练窗口的等价性声明。

实际 hooks 验证四次探针总计 4 次 Video output-head 调用、0 次 Action query 调用、0 次 text-embedding 调用；每层只处理未来查询。将 observation prefill 替换为直接报错的函数时仍能通过。另检查 cache 张量不变、全局 RNG 不变、导出开关不改变 Full-N=10 动作、探针之后重跑的动作逐元素不变。

本次 CPU 测试四个 seed 的 velocity 最大绝对差均为 **0.0**。这是当前小模型/CPU 的实测值，不外推为 GPU/BF16 必须逐位相同。

**发布权重的单状态 H100/BF16 验证现已执行，详细结果见第 8 节。** 小模型 CPU 测试及该单状态实现核验均不是 LIBERO rollout 的 residual-reliability 结果。

## 5. 验证与复现

```bash
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python experiments/libero/audit_future_prior_inputs.py \
  --pilot /share/L202500128/ckpt/FastWAM/audits/20260912_034314/audit \
  --expansion /share/L202500128/ckpt/FastWAM/audits/20260912_followup_v1/expansion \
  --reference-csv audit_runs/followup_20260912_v1/analysis/A_transitions.csv \
  --output audit_runs/future_prior_feasibility_recheck
.venv/bin/python -m pytest -q tests/test_future_prior_inputs.py
.venv/bin/python -m pytest -q tests/test_future_prior_probe.py
```

输出目录必须尚不存在，脚本不会覆盖旧审计。两组专项测试结果：**17 passed（输入 8、探针 9）**。输入测试覆盖时间槽映射、无效组拒绝、动作尾部偏移和单位、非法观测拒绝，以及两份实际 scheduler 的 flow 参数化；探针测试范围见上一节。全量原始数据检查是上面的独立脚本执行结果，不应由单元测试代替。

带逐 seed 数值误差及实际调用计数的测试记录：[probe_cpu_tests.xml](../audit_runs/future_prior_feasibility_20260919/probe_cpu_tests.xml)。该记录可能同时包含已有 cache/feature 接口的回归测试；其中所有小模型结果均不能替代发布权重验证。

本次连同已有 feature/first-step 接口的回归测试共 **33 passed，0 failed，0 skipped**：

```bash
.venv/bin/python -m pytest -q \
  tests/test_future_prior_probe.py tests/test_future_prior_inputs.py \
  tests/test_feature_nstar_audit.py tests/test_first_step_scalar_audit.py \
  -o junit_family=xunit1 \
  --junitxml=audit_runs/future_prior_feasibility_20260919/probe_cpu_tests.xml
```

`input_audit.json` 是此前原始数据核验的记录；其中 model-call 数为零指该输入核验未对真实 transition 运行模型，不包含后来独立的小模型 CPU 测试。

## 6. 已授权的协议选择与未完成项

保留原始要求时，E=10 的原生下一状态未来槽不存在，不能提交一个声称满足该要求的 B 实验。

用户已明确授权 **E=16 的独立 Full Fast-WAM 对照**，使槽 1 对齐下一次重规划。需要新采集无损、训练 cadence 的双摄像头帧，并重新建立匹配的 A 标签。这会改变 receding-horizon 策略，full overlap 也从 22 变为 16；原 545 行仍保留为 E=10 数据，不混入新实验。执行顺序为先通过发布权重 GPU 核验，再启动新的 E=16 rollout。授权记录见 [AUTHORIZATION.md](../audit_runs/future_prior_probe_20260919_v1/AUTHORIZATION.md)。

实现核验已由 v2 通过。完整原目标的四-seed transition/真值、三种 R、seed 稳定性、相关/MI/分类统计、drift/错配对照与图，现已在单 episode pilot 上跑通，见第 14 节；尚需全量跨任务数据与科学解读，不能用 pilot 替代。没有训练分类器、按 residual 改变控制策略、实现 adaptive sigma/dynamic N，或声称加速。

## 7. v1 单状态 GPU 实现核验配置

这是与 E=16 协议选择独立的技术核验，不是 B 的替代实验。使用原 `libero_10/task0/ep0/chunk0` 冻结观测及其原始 action noise，不执行任何环境动作，不计算 R。

- [输入准备器](../experiments/libero/prepare_future_probe_validation.py)：只提取一个状态，校验原 H=32、D=7、E=10、NFE=10 协议并保存输入 SHA-256。
- [GPU 核验程序](../experiments/libero/validate_future_prior_probe.py)：校验 checkpoint、stats、text encoder、VAE 的已知 SHA-256；分别运行 eager/compiled Action planning，四个 probe seeds；比较导出开关、探针前后动作，检查 KV/conditioning/RNG 不变、禁止观测重算，并用 hooks 记录调用。
- [启动脚本](../scripts/run_future_probe_validation.sh)：验证源代码快照/输入哈希、CUDA 和单卡可用显存；原 E=10 对齐检查继续拒绝 residual pairing。没有训练、权重更新、视频解码或 rollout。

预注册 GPU 容差：缓存与双槽完整 forward 的 velocity relative-L2 ≤ 0.02 且 max-abs ≤ 0.25；原日志动作 replay RMSE ≤ 0.001。导出开关和探针前后动作则要求**逐位相同**。这些是实现一致性门槛，不是 future residual 指标，也不是科学假设的判据。失败不自动修改门槛。

GPU 核验程序的共同逻辑已用实际小尺寸 CPU 模块测试；加上输入冻结、防覆盖、校验失败测试，当前专项测试共 **19 passed**，记录在 [probe_preflight_tests.xml](../audit_runs/future_prior_feasibility_20260919/probe_preflight_tests.xml)。尚不能据此声称真实 GPU 通过。

缓存存储寿命检查不只重放相同输入：在正常 replay 之后，再用取负图像、proprio 加 0.125 的合成输入调用一次 planning，确认新 cache 确实不同、旧 cache 仍保持原哈希。这只是排查 compiled graph 输出缓冲区覆盖；不执行其动作，不把这个合成变化当作额外真实数据或 residual 样本。

已使用 `loop / share-space-01e / computing-cluster-01e-02`、`N6lS.Iu.I10.1`、单 worker、SPOT、NORMAL、20 分钟执行上限（另有 30 秒终止宽限）、无自动重试；沿用已使用的 immutable-tag 镜像和用户 AFS 挂载。提交后的 describe 确认 1 卡/22 vCPU/230 GiB 的申请、命令、镜像、AFS 类型及子目录挂载均正确。实际 worker 的 nvidia-smi 与 PyTorch 均确认 **NVIDIA H100 80GB HBM3**，PyTorch 2.7.1+cu128 / CUDA 12.8。已安装官方 `ws` CLI 组件，并确认 workspace 与资源池关联 ACTIVE；该返回不含数值成员 quota，提交走正常 ACP 准入检查，未覆盖配额。

`loop-cluster-operations` 技能要求对新增计费任务明确确认目标并获得授权；用户此前回复同时批准上文两项确认。任务 **`pt-b8hsfias`** 于 2026-09-19 12:14:58 +08:00 创建，display name 为 `fastwam-future-probe-smoke-0919-v1`，于 **12:39:06 +08:00** 结束为 FAILED。提交记录及不可变源码、输入清单位于 [future_prior_probe_20260919_v1](../audit_runs/future_prior_probe_20260919_v1/submission.json)。输出目录为 `/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v1`。没有自动重试。

## 8. v1 实际结果与 v2 的同模式基准

实际结果：[RUN_RESULT.json](/data/ckpt/FastWAM/audits/20260919_future_probe_validation_v1/RUN_RESULT.json)，SHA-256 为 `b710b51a504a33e5b65e61a053703be5b06c4723657a1e422a75cc0edce47e93`。该文件及 v1 冻结源码不修改。

| 核验项 | eager | compiled |
| --- | ---: | ---: |
| 四 seeds 缓存未来 forward 对双槽完整 Video forward | 全通过；误差均 0 | 全通过；relative-L2 0.00666–0.00722；最大 abs 0.0625 |
| 导出开关/探针前后动作差异 | 逐位不变 | 逐位不变 |
| KV/conditioning、不同输入下一次 planning 后的缓存寿命、RNG | 全通过 | 全通过 |
| 四个探针实际 Video head / Action query / text embedding 次数 | 4 / 0 / 0 | 4 / 0 / 0 |
| 对原日志 action RMSE（门槛 ≤0.001） | **0.0038479494，失败** | **0.0，通过** |

原 Pilot 的实际 `manager_config.yaml:187` 是 `compile_action_infer: true`，并非 eager；该配置 SHA-256 为 `ab4d831628706dea6ad1295864a170895bc1a7f24aaf02c8c33f3d29d9804def`。因此 v1 唯一失败比较跨越了执行模式。结果证明此状态下普通 eager 动作与旧 compiled 日志不同，**尚不单凭这一点断言全部差异一定来自编译数值效应**；需要无探针旧源码的同模式重放来排除其他回归。

v2 增加 [reference_future_probe_actions.py](../experiments/libero/reference_future_probe_actions.py)：在独立进程中加载已验证的 Experiment-A 冻结源码（106 文件，内容 SHA `4e6edc5811b753f580c0e730b36cb45366555c329d943a1c84f5f587255ee0fd`），相同权重/观测/proprio/噪声，分别产生无探针 eager 和 compiled 动作。当前代码按模式与其比较，RMSE 阈值仍为 0.001；compiled 还必须通过原日志重放。eager 对旧 compiled 日志仍保留为诊断项，不再冒充同模式回归测试。

这是公开说明的**比较基准修订**，不是把 v1 的 FAILED 改为通过；不提供同模式冻结基准时，验证器仍保留 v1 门槛。Video 一致性阈值、动作逐位不变要求、KV/RNG/调用计数约束全部保留。v2 已获授权并完成 GPU 实测；提交历史见第 11 节，结果见第 12 节。

## 9. E=16 采集与分析实现（真实 pilot 结果见第 14 节）

- [future_prior_collection.py](../experiments/libero/future_prior_collection.py)：`FUTURE_PRIOR.enabled` 默认关闭；启用时约束 H32/E16/N10、shift5、seed42、compiled、30 步初始等待与原 gripper 处理，不允许其他干预或 ensemble。复用该次正常规划 KV，四次独立 Video 探针后只保留 CPU 产物。每一步验证执行动作等于原 Full chunk 前缀，无损记录两路 RGB 的 [0,4,8,12,16] 帧；终止短 chunk 保存但不构造下一次规划标签。下一次规划的观测必须逐元素等于上个 chunk 的 +16 图像。
- [build_future_prior_residuals.py](../experiments/libero/build_future_prior_residuals.py)：离线检查 episode/plan 完整性、哈希、全量预期覆盖、固定噪声及 reconstruction 符号；由五帧真实 clip 经训练预处理和原 VAE scale/causal 编码取槽 1。只加载 VAE，不额外调用 Action/Video DiT。重新计算 E16 的 K4 与 full-overlap16 标签，写四-seed 表和可重算的 latent 文件。
- [analyze_future_prior.py](../experiments/libero/analyze_future_prior.py)：三种指标全报告，主指标为四个标量 R_l2 的均值；样本数按 transition 而非四倍 seed 行数计算。输出 pooled/per-task/task-demeaned Spearman，固定 8-quantile-bin MI（nats）及 128 次全局/任务内 shuffle 基线、-R 的 reliable AUROC/AP、六组 seed 间排名和每个 seed 对均值的排名、current-state drift、32 次全局及任务内 i≠j future 错配、三种图。AP 为非插值 average precision，非梯形 PR 面积；不报告把相关 transition 当 iid 的显著性 p 值。

重要预处理区别：原控制策略保留 PIL uint8 resize；未来 GT 严格用训练的 float `ToTensor → Resize → 相机水平拼接 → Normalize` 路径，不能为了图像相等而暗改政策。current-state drift 的两端都用正常规划导出的静态 slot0 latent，约定一致，但它不是 future slot1 真值。

拟用原 12 个任务（4 suites × task0/1/2），每任务固定初始状态 0/1/2，共 36 episodes，包含失败 episode，不按成功情况追加采样。不是声称会产生原来的 545 个 transition。新数据的完整覆盖与 episode 终止信息必须验证后才做统计。

CPU 测试已覆盖真实小模型探针、训练 `RobotVideoDataset._get` 预处理逐元素对照、采集开关前后实际控制循环相同动作（仅模拟器用 stub）、终止短 chunk、坏观测/执行偏移拒绝、真实 NPZ/CSV/图生成的合成数据端到端测试，以及文件被改动时拒绝分析。它们不构成真实 VAE GPU clip 编码或 LIBERO 科学结果。

## 10. v2 冻结之后的 E16 启动链路检查（仅本地准备）

本节代码在工作树中继续完善，**没有修改 v2 的 196 文件冻结快照**（SHA `ed4f861c8e260c31b50c3ec983f0350076c00b54286b4f67ca05200e68936b0f`），也没有新增 GPU 提交。

新增 [verify_future_prior_gate.py](../experiments/libero/verify_future_prior_gate.py)：E16 启动必须具备真正通过的 v2 GPU 结果、匹配的结果哈希和冻结同模式基准；逐项检查两种模式、四个 seeds、数值阈值和调用次数，并验证采集源码中的模型/预处理/探针路径与 GPU 核验版本一致。`passed=true` 的空声明、遗漏检查项、放宽阈值、改过模型代码、v1 的 FAILED 结果均不能通过。此程序本身不授予作业提交权限。

新增 [run_future_prior_pipeline.py](../experiments/libero/run_future_prior_pipeline.py) 及 [有限时启动脚本](../scripts/run_future_prior_pipeline.sh)：

- pilot 为 `libero_10/task0`、固定初始状态 0 的一个 episode；至少要得到两个真实连续 transition，并完成 VAE 真值、四-seed 表、controls 和图，才能建立后续 full 的技术前置条件。
- full 为原 12 任务、每任务固定 0/1/2 初始状态的 36 episodes，必须匹配已完成 pilot 的源代码与 GPU 核验结果。所有成功/失败 episode 都纳入，不按成功数追加。
- 两阶段各自使用唯一输出目录、无自动重试，显式校验模型资产哈希；记录真实 nvidia-smi / PyTorch 硬件、配置和每阶段持久化日志。完整数据覆盖、worker 无失败/未完成任务、分析产物和哈希均通过才写阶段完成标记。
- 启动脚本的执行上限为 pilot 1 小时、full 4 小时（另各有 30 秒终止宽限）。pilot 和 full 均分别获得明确授权后提交，见第 13、15 节；不是自动从 pilot 启动 full，也没有扩大此前 v2 的单卡 20 分钟授权。各任务均零自动重试。
- 阶段完成标记只说明流水线产物完整，不表示研究假设成立，也不将总 goal 自动标为完成。真实统计还需要结合任务、drift、错配 future、seed 稳定性共同解读。

离线读取进一步要求：seed42 Gaussian 初始噪声、shift5 proper-N10 的实际 BF16 timestep/delta、proprio 形状、四个 sigma1/slot1 的 forward traces。新计算的 noise/timestep/delta 与已冻结原 Pilot 的真实输入逐值相等，最大误差均为 **0.0**。这样即使重新计算了文件哈希，错误 schedule 的产物仍会被拒绝。

另用真实 `VideoVAE38_`（小尺寸随机权重，CPU）做时序结构测试：9 帧输出 3 槽，前 5 帧输出 2 槽；前两槽与完整 9 帧编码的对应槽最大差 **0.0**，改变后四帧不影响它们。单独编码第 +16 终点图像与 slot1 的最大差为 **0.17786224**；该数值只是结构反例，不是发布模型的预测误差。重新编码相同 clip 逐位相同，验证 VAE 会清理上一 clip 的历史。记录见 [causal_vae_structure_tests.xml](../audit_runs/future_prior_feasibility_20260919/causal_vae_structure_tests.xml)。

v2 GPU 总门槛现已通过；真实 E16 pilot 的五帧 VAE GT、表/统计/图也已完成，见第 14 节。原目标仍缺全量跨任务数据和最终科学判断。合成测试或单 episode pilot 均不替代完整交付物。

## 11. v2 正式提交历史（最终结果见第 12 节）

用户回复 `授权提交 v2` 后，按冻结计划创建了 **`pt-ev928uta`**，时间为
2026-09-19 **15:50:38 +08:00**。配置为原 `loop / share-space-01e /
computing-cluster-01e-02` 资源池，`N6lS.Iu.I10.1` 单 worker，申请 1 GPU、
22 vCPU、230 GiB，SPOT / NORMAL；执行上限 1200 秒、终止宽限 30 秒、
无自动重试。排队时间不包含在 worker 的执行上限内。

提交前验证 v2 196 文件及旧基准 106 文件的全部源码哈希、原始单状态输入
及资产清单哈希；未发现重复 v2 任务，输出目录不存在。目标池即时查询显示
14 张空闲 SPOT GPU；这不是硬件分配保证。工作区与池关联 ACTIVE，未返回
数值成员 quota；采用正常 ACP 准入，未覆盖配额。

提交后 describe 已确认命令、镜像、1 卡申请、用户 AFS 子目录及零重试设置
均与计划一致。首次状态为 STARTING / worker Pending，**尚不能声称实际
GPU、CUDA 或核验结果已验证**。运行后必须检查 worker 的硬件输出、
`RUN_RESULT.json` 与哈希匹配的 `GPU_SMOKE_COMPLETE.json`，不能仅凭
平台 SUCCEEDED 判断实现通过。

可追溯记录：[submission.json](../audit_runs/future_prior_probe_20260919_v2/submission.json)、
[授权范围](../audit_runs/future_prior_probe_20260919_v2/AUTHORIZATION.md)。
v1 产物和 v2 冻结源码均未修改；此次授权不包含 E16 采集或新重试。

## 12. v2 实测通过及结论修订

任务 `pt-ev928uta` 于 2026-09-19 17:10:25–17:21:02 +08:00 执行（10 分 37 秒），平台终态 SUCCEEDED、零重试。真实硬件为 NVIDIA H100 80GB HBM3；PyTorch 2.7.1+cu128 / CUDA 12.8。不是仅依据平台状态：已读取两种模式的完整数值、调用记录、结果与完成标记哈希，并重新计算保存 NPZ 中的 velocity 误差和 `noise-velocity` 重建。

- 新 eager 对旧源码 eager、新 compiled 对旧源码 compiled：动作 RMSE/max-abs 均为 **0**；compiled 对原日志也为 **0**。
- 旧源码自身的 eager 对 compiled 动作 RMSE 为 **0.00384794947**，旧 compiled 动作逐元素等于原日志。因此在**这一个冻结状态**上，v1 的跨模式差异在未加探针的旧源码中已存在，不是探针引入的动作回归。不外推为全部状态的保证。
- 导出开关、探针前后动作逐位不变；KV、conditioning、RNG 与跨下一次不同输入 planning 的缓存寿命检查全通过。
- 每种模式四 seeds：额外 Video head 调用 4 次、Action query 0 次、text embedding 0 次；sigma=1、timestep=1000、native slot=1、每层仅 98 个未来 queries 对 196 个 keys。探针不重算 observation prefill。
- eager velocity 误差均 0；compiled relative-L2 为 0.00665593–0.00722236，max-abs 最大 0.0625，均在原阈值 0.02 / 0.25 内。该数值是缓存 forward 一致性误差，**不是未来预测对真实世界的 residual**。

完整记录：[v2 RESULTS.md](../audit_runs/future_prior_probe_20260919_v2/RESULTS.md)。结果 SHA-256 为 `7597125ec8f435420030d2d2e0efb746b9d856b438f5e2a3603ca49fee28682f`。E10 residual pairing 仍明确拒绝；此次 rollout 数为 0，`experiment_B_complete=false`。后续独立 E16 pilot 见第 13 节，通过真实采集/VAE/分析链路后，再申请全量实验，不能据本节声称 R 能判断 action prior 是否过时。

## 13. E16 pilot 正式提交

用户明确回复“授权提交原池单卡 SPOT pilot”，据此于 2026-09-19 18:28:25 +08:00
创建 **`pt-rt34m55o`**。原池 `computing-cluster-01e-02`、单 worker / 单 GPU
`N6lS.Iu.I10.1`、22 vCPU/230 GiB、SPOT/NORMAL，执行上限 3600 秒、30 秒终止宽限、
零自动重试。只包含 `libero_10/task0` 固定初始状态 0 的一个完整 episode，不自动提交 full。

204 文件不可变源码 SHA 为 `b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7`；
提交前完整哈希、通过的 v2 证据及 69 个模型/预处理/探针受保护文件一致性均通过。
CPU 回归 56 passed，输出目录不存在，无重复任务。workspace/原池关联 ACTIVE；
即时池查询为 6 张空闲 SPOT 卡，不代表分配保证。数值成员 quota 未由 describe 暴露，
走正常 ACP 准入，未覆盖配额。

首次 describe 确认 18:28:32 +08:00 开始，平台 RUNNING、worker Running；命令、
镜像、单卡申请、用户 AFS volume/subdir/type/mount 与零重试设置均匹配。
18:31:25 +08:00 读取 worker 的 AFS `runtime.json`：实际 NVIDIA H100 80GB HBM3，
PyTorch 2.7.1+cu128 / CUDA 12.8；资产哈希校验完成，采集阶段已启动且 manager config
已写出。此时尚未验证 rollout 步数推进，也无科学结果；仍需读取阶段日志、
哈希匹配的 CSV/GT/分析产物和完成标记。

记录：[pilot README](../audit_runs/future_prior_e16_pilot_20260919_v1/README.md)、
[submission.json](../audit_runs/future_prior_e16_pilot_20260919_v1/submission.json)。
输出：`/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1`。

## 14. E16 pilot 实测完成，科学结论保持审慎

`pt-rt34m55o` 最终 SUCCEEDED，18:37:25 +08:00 结束，运行 8 分 53 秒、零重试。
采集、released causal-VAE 真值、分析三个阶段退出码均为 0。固定 `libero_10/task0/init0`
成功完成；26 次 planning、411 个控制动作，25 个 E16 transition，100 行四-seed CSV。
最后一个 chunk 仅执行 11 步，没有下一次 planning，未将它冒充有效 transition。

| 信号 | K4 Spearman | reliable AUROC | reliable AP |
| --- | ---: | ---: | ---: |
| R_l2 | 0.256923 | 0.619048 | 0.803787 |
| R_cos | 0.273846 | 0.611111 | 0.812243 |
| R_rel | 0.270769 | 0.611111 | 0.812243 |
| drift_l2 | 0.163846 | 0.714286 | 0.879564 |
| drift_cos | 0.225385 | 0.761905 | 0.901149 |
| drift_rel | 0.230769 | 0.746032 | 0.896081 |

18/25 transition 的 e_K4<0.1；e_K4 均值 0.148729，中位数 0.058333。
R_l2 单 seed 与均值排名 rho=0.981538–0.999231，seed 稳定；但主指标 MI=1.040497，
不超过全局/任务内 shuffle 均值 1.058488/1.051384。真正错配 future 后，主指标平均 rho
变成 -0.200721/-0.215216，正确配对的正相关不再保留。只有一个任务，task-demeaning
与 pooled 数值相同，不构成独立跨任务证据。R 的连续相关略高、分类表现却低于 drift，
因此只能说技术链路通过，**尚未证明超越简单观测变化的可靠性信号**。

收取时逐一复核全部原始 plan、帧对齐/执行前缀/固定噪声/实际调用、CSV/latent 哈希，
从保存张量复算三种 residual、动作标签、六种信号的秩相关/AUC/AP，重算 MI/seed/错配
controls，并查看三幅图，均一致。没有重跑 GPU VAE，也没有改写 worker 产物。
详细数字、限制、图与 CSV 链接见 [pilot RESULTS.md](../audit_runs/future_prior_e16_pilot_20260919_v1/RESULTS.md)。

下一步仍是固定原协议的 12 tasks × 3 initial states 全量采样，不按 pilot 改指标/阈值；
full 已在上述独立提案之后另获授权，见第 15 节。完整 Experiment B、总目标、adaptive prior 的科学前提均未宣告完成。

## 15. E16 full 正式提交

用户针对 12 tasks × 3 个固定初始状态、原池单卡 SPOT、4 小时上限、无自动重试的
具体提案回复“授权”。2026-09-19 **22:49:42 +08:00** 创建 **`pt-zoi68f2m`**，
display name `fastwam-future-prior-e16-full-0919-v1`。

沿用 pilot 的同一份 204 文件不可变源码（SHA
`b037b438d6798b88fd7c9020a36e250981d13ba447c8c7f415dae46b512a0bf7`）、相同镜像、
模型资产和协议，消费已通过的 v2 核验与 25-transition pilot 产物作为技术前置条件。
四 suites 的 task0/1/2，各固定初始状态0/1/2，共36 episodes，纳入失败，不按成功补采；
不将 pilot 数据再次合并到 full 统计，不按 pilot 结果修改指标/阈值。

资源：`loop / share-space-01e / computing-cluster-01e-02`，`N6lS.Iu.I10.1`
单 worker / 1 GPU / 22 vCPU / 230 GiB，SPOT/NORMAL。执行上限14400秒，另30秒
终止宽限，零重试。提交前验证源码、v2、pilot完成标记/九项产物哈希、完整task覆盖、
资产清单及输出目录不存在，并检查无重复full任务。工作区/原池关联ACTIVE；
即时池查询显示11张空闲SPOT卡，非分配保证。未覆盖配额，采用正常ACP准入。

首次describe为INIT/worker Pending，随后为STARTING；已确认解析后的命令、镜像、
单卡申请、原池、AFS volume/subdir/type/mount和零重试设置正确。
实际GPU型号、采集步数与结果仍需worker产物验证，不能从规格或平台状态推断。

记录：[full README](../audit_runs/future_prior_e16_full_20260919_v1/README.md)、
[submission.json](../audit_runs/future_prior_e16_full_20260919_v1/submission.json)、
[授权范围](../audit_runs/future_prior_e16_full_20260919_v1/AUTHORIZATION.md)。
输出：`/data/ckpt/FastWAM/audits/20260919_future_prior_e16_full_v1`。

23:22 +08:00 后续实测：worker `nvidia-smi` 和 PyTorch 均报告单张 H100 80GB HBM3，
torch 2.7.1+cu128 / CUDA 12.8。全部 12 tasks × 3 初始状态的 36 episodes 采集完成，
408 plans、372 transitions；33 成功、3 失败均保留，没有按成功补采。
采集阶段 returncode=0、1641.38 秒，当前正在 causal-VAE 真值编码。
此时没有最终 full marker 或科学结论；收取脚本已在 pilot 上验证，不修改冻结源或 worker 产物。

## 16. E16 full 完成与修订结论

`pt-zoi68f2m` 于2026-09-19 23:24:01 +08:00 SUCCEEDED，运行32分02秒、零重试。
36固定episodes包含33成功和3失败，408 plans、372真实连续transitions、1488行四-seed CSV。
采集、真实causal-VAE GT、分析阶段退出码均0；复核全部源/产物哈希、原始plan、帧对齐、
执行前缀、固定噪声/实际调用、距离/标签、全部统计与64次真正future错配，均通过；三幅图已查看。

R_l2 pooled rho=0.470561、task-demeaned=0.400126，AUROC=0.748277、AP=0.907474；
对应drift rho=-0.231774、AUROC=0.410484（固定低drift为可靠方向，不代表drift完全无信息）。
控制task+drift后的partial rank=0.386023。主指标MI=0.185409，高于global/within-task shuffle
q95=0.091038/0.111027。真正错配future后平均rho=0.055044/-0.048732；
单seed与M4均值排名rho=0.995537–0.996870。

**联合证据支持本E16观察性数据中的prior可靠性信号，修订pilot阶段的证据不足结论。**
不能只看pooled值：10/12 task主指标rho为正，libero_goal较弱，部分task stale极少或没有。
相邻transition相关、任务/episode长度不均，没有held-out或闭环干预，不能声称普适可靠、
成功率改善或加速。原E10无严格native GT的判断不变，不混合旧545样本。

交付、全部三指标及对照、任务内数字、CSV和三幅图见
[full RESULTS.md](../audit_runs/future_prior_e16_full_20260919_v1/RESULTS.md)。
[RESULT_RECHECK.json](../audit_runs/future_prior_e16_full_20260919_v1/RESULT_RECHECK.json)
单独记录科学审阅完成；不改写worker自动marker的历史false字段。
本轮授权E16版审计已完成，没有实施adaptive prior/sigma/N；下一阶段需要另立协议并授权。
