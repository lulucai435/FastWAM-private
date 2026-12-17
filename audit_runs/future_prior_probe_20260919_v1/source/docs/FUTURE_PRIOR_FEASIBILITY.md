# Previous-action prior：Experiment B 输入与时间对齐审计

日期：2026-09-19。**状态：输入核验及独立缓存探针 CPU 验证完成；完整 Experiment B 未完成，未提交新 GPU 作业。**

这里的 B 指新提出的 future-residual reliability audit，不是旧报告中的 warm-start 对照实验。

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

**发布权重、H100/BF16/compiled 路径尚未做探针验证。** 小模型 CPU 通过不构成 LIBERO 结果，也不证明 GPU 误差界或研究假设。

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

## 6. 待明确的协议选择与未完成项

保留原始要求时，E=10 的原生下一状态未来槽不存在，不能提交一个声称满足该要求的 B 实验。

若明确允许 **E=16 的独立 Full Fast-WAM 对照**，可以使槽 1 对齐下一次重规划；但需要新采集无损、训练 cadence 的双摄像头帧，并重新建立匹配的 A 标签。这会改变 receding-horizon 策略，full overlap 也从 22 变为 16；不能继续把原 545 行当成这个新实验的数据。未获此协议变更选择前不擅自实施。

完整原目标仍待完成：发布权重上的缓存探针运行验证、四个 seeds 的真实 transition 预测、精确对齐真值、R_l2/R_cos/R_rel、seed 稳定性、pooled/per-task/task-demeaned Spearman、MI 与 shuffle 基线、以 -R 为 reliable 正类得分的 AUROC/AUPRC、current-state drift 对照、错配 future 对照，以及散点图。没有训练分类器、改变控制策略、实现 adaptive sigma/dynamic N，或声称加速。

## 7. 已准备、尚未提交的单状态 GPU 实现核验

这是与 E=16 协议选择独立的技术核验，不是 B 的替代实验。使用原 `libero_10/task0/ep0/chunk0` 冻结观测及其原始 action noise，不执行任何环境动作，不计算 R。

- [输入准备器](../experiments/libero/prepare_future_probe_validation.py)：只提取一个状态，校验原 H=32、D=7、E=10、NFE=10 协议并保存输入 SHA-256。
- [GPU 核验程序](../experiments/libero/validate_future_prior_probe.py)：校验 checkpoint、stats、text encoder、VAE 的已知 SHA-256；分别运行 eager/compiled Action planning，四个 probe seeds；比较导出开关、探针前后动作，检查 KV/conditioning/RNG 不变、禁止观测重算，并用 hooks 记录调用。
- [启动脚本](../scripts/run_future_probe_validation.sh)：验证源代码快照/输入哈希、CUDA 和单卡可用显存；原 E=10 对齐检查继续拒绝 residual pairing。没有训练、权重更新、视频解码或 rollout。

预注册 GPU 容差：缓存与双槽完整 forward 的 velocity relative-L2 ≤ 0.02 且 max-abs ≤ 0.25；原日志动作 replay RMSE ≤ 0.001。导出开关和探针前后动作则要求**逐位相同**。这些是实现一致性门槛，不是 future residual 指标，也不是科学假设的判据。失败不自动修改门槛。

GPU 核验程序的共同逻辑已用实际小尺寸 CPU 模块测试；加上输入冻结、防覆盖、校验失败测试，当前专项测试共 **19 passed**，记录在 [probe_preflight_tests.xml](../audit_runs/future_prior_feasibility_20260919/probe_preflight_tests.xml)。尚不能据此声称真实 GPU 通过。

缓存存储寿命检查不只重放相同输入：在正常 replay 之后，再用取负图像、proprio 加 0.125 的合成输入调用一次 planning，确认新 cache 确实不同、旧 cache 仍保持原哈希。这只是排查 compiled graph 输出缓冲区覆盖；不执行其动作，不把这个合成变化当作额外真实数据或 residual 样本。

拟用 `loop / share-space-01e / computing-cluster-01e-02`、`N6lS.Iu.I10.1`、单 worker、SPOT、NORMAL、20 分钟执行上限（另有 30 秒终止宽限）、无自动重试；沿用已使用的 immutable-tag 镜像和用户 AFS 挂载。实时只读查询确认该 spec 为 1 卡/22 vCPU/230 GiB，并在检查时看到池中 14 张 SPOT 空闲卡；不保证未来调度容量。实际 GPU 型号仍须 worker 内验证。`ws` CLI 组件未安装，未通过该组件单独读取当前成员 quota；提交前仍需处理 quota 可用性。

`loop-cluster-operations` 技能要求对新增计费任务明确确认目标并获得授权，因此目前仅准备材料，没有创建 ACP 任务。这份 GPU 授权与“允许 E=16 新数据协议”是两个不同决定。
