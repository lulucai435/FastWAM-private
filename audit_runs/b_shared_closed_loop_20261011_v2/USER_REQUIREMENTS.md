# Codex Handoff — FastWAM B_shared Full Closed-loop Evaluation

## Goal

完成 FastWAM **B_shared Video-KV Pruning** 的完整闭环评估，最终拿到 LIBERO 和 RoboTwin 的真实 **Success Rate (SR)**，而不只是 frozen-state Action RMSE。

**Do the implementation AND execute evaluation. Do not stop at a plan, smoke test, or code integration.**

本轮不训练、不重新校准 prototypes、不改变 backbone，不开发新的 selector，也不把 KV 数量减少视为加速结果。

## 1. Reuse existing validated artifacts

工作目录：`/data/code/FastWAM`

复用之前已验证的 A/B pruning 代码与两个 benchmark 的实验 worktree。不要从零重写 selector，也不要直接覆盖生产代码。

**LIBERO**

- 原实验：`audit_runs/ab_video_kv_pruning_20261010_v1/`
- Checkpoint：`audit_runs/fixed_n_closed_loop_20260917_assets/libero_uncond_2cam224.pt`
- Checkpoint SHA256：`1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579`
- Prototypes：`results_v1/calibration_query_prototypes.pt`（相对于原实验目录）
- Prototype SHA256：`5e02236f94ded45d3cba100c2d9ef1f943bcaf8ec3f34e60c49b17fd6afa1033`

**RoboTwin**

- 原实验：`audit_runs/ab_video_kv_pruning_robotwin_20261010_v1/`
- Checkpoint：`data/robotwin_h64_assets/release/robotwin_uncond_3cam_384.pt`（此次使用的仍是 H32 inference）
- Checkpoint SHA256：`776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63`
- Prototypes：使用原实验 `results_v1/calibration_query_prototypes.pt`
- Prototype SHA256：`1c29dd70bcb5c5d661267f9723ab26af52ea97d3dc4f0fa731976d4cf3e29f2`

运行前验证实际文件路径、checkpoint、prototype 和数据统计文件的哈希；找不到文件则从旧实验真实产物定位，不能临时重训 prototypes 或静默回退其他文件。

两个 benchmark 使用各自的 prototype bank，不能混用。

## 2. Fixed experimental settings

| Setting | LIBERO | RoboTwin |
|---|---|---|
| Action horizon | 32 | 32 |
| Denoising steps | 10 | 10 |
| Executed actions per plan | 10 | 24 |
| Action dimension | 7 | 14 |
| Full Video tokens | 98 | 120 |
| B_shared 50% | keep49 | keep60 |
| B_shared ~25% | keep25 | keep30 |

固定三种方法：

1. `Full`：原始完整 Attention，不启用 selector。
2. `B_shared_50`：Video KV 保留约 50%。
3. `B_shared_25`：Video KV 保留约 25%。

两档预算全部执行，不根据先看到的 SR 动态停止或更换保留率。

保持原 benchmark 的 observation preprocessing、action normalization、gripper conversion、sigma schedule、random seed、action execution 和 success 判定逻辑。

## 3. Integrate B_shared into real environment rollout

**LIBERO entrypoints**

- `experiments/libero/eval_libero_single.py`
- `experiments/libero/run_libero_manager.py`
- `configs/sim_libero.yaml`

**RoboTwin entrypoints**

- `experiments/robotwin/fastwam_policy/deploy_policy.py`
- `experiments/robotwin/fastwam_policy/deploy_policy.yml`
- `experiments/robotwin/eval_robotwin_single.py`
- `experiments/robotwin/run_robotwin_manager.py`
- `configs/sim_robotwin.yaml`

为两套 policy 提供一致的配置接口：

```yaml
EVALUATION:
  ab_mode: full          # full / B_shared
  ab_keep: null          # 49/25 or 60/30
  ab_prototype_path: null
```

在 RoboTwin 中需要把配置经过 `eval_robotwin_single.py`、`deploy_policy.yml` 正确传递到 `get_model()` 和 `WorldActionRobotWinPolicy`，不能只在外层 manager 设置参数。

**核心执行逻辑**

```text
Real environment observation
    ↓
Original observation preprocessing
    ↓
Video-DiT full prefill
    ↓
Load current Video KV
    ↓
B_shared:
  frozen Action-Q prototypes
  + current Video K
  → per-head relevance scores
  → average 24 heads' scores within each layer
  → shared Top-K Video indices
    ↓
Compact Video KV + all 32 Action KV
    ↓
Action-DiT, 10 denoising steps
    ↓
Action chunk [32, action_dim]
    ↓
Original denormalization / gripper conversion
    ↓
Execute E10 (LIBERO) or E24 (RoboTwin)
    ↓
Next observation and replan
```

严格要求：

- 完整 Video prefill 不变。
- 每次 observation 重新计算 selection；每层仅选择一次。
- 同一层的 24 heads 使用相同 Video token indices，但使用各自的 KV vectors。
- 同一次 planning 的 10 个 denoising steps 固定这组 indices。
- 保留全部 32 个 Action Q/K/V。
- 保留并正确裁剪原始 mixed attention mask。
- 不使用当前 Action Q 或环境未来信息选 token。
- Episode reset / 下一次 planning 不得复用上一 observation 的 masks。
- 如果 B_shared 未真正生效、shape 错误、prototype 不匹配或发生 fallback，直接报错。

**本轮 SR 先保留已经通过 frozen-state 数值测试的 selector 实现。不要同时修改 mask 广播、SDPA kernel 或 pruning algorithm。**

## 4. Make Full and B_shared numerically comparable

当前 LIBERO 默认启用 `compile_action_infer=true`，但旧 B_shared pilot 使用 eager inference。

首轮主实验统一：

```yaml
EVALUATION:
  compile_action_infer: false
```

即：

- Full eager vs B_shared eager；
- 使用同一 checkpoint、scheduler、seed 和 action execution；
- 不把 Full compiled 与 B_shared eager 的数值差异误判为 pruning effect。

RoboTwin 同样保持原先的 eager 路径。

先完成一次真实模型 preflight：

- Full selector-null 与 plain Full 的动作一致；
- 保存的 frozen states 上复现原 B_shared 行为；
- 验证全部 30 层、24 heads 和 Video/Action KV shapes；
- 验证 replan 后 masks 更新、同一次 denoising 内索引不变；
- 无 NaN、Inf、mask mismatch、遗漏 Action Q/K/V。

禁止根据 rollout 成功率修改 selector 参数。

## 5. Full LIBERO evaluation

使用原生：

```text
experiments/libero/run_libero_manager.py
```

覆盖默认四个 suites：

- `libero_spatial`：10 tasks
- `libero_object`：10 tasks
- `libero_goal`：10 tasks
- `libero_10`：10 tasks

**合计 40 tasks。**

固定：

- 50 trials/task；
- 原始初始化状态、环境 reset、任务说明和 success detector；
- H32 / N10 / E10；
- `num_steps_wait=30`；
- `binarize_gripper=true`；
- `use_action_ensembler=false`。

Full、B_shared_50、B_shared_25 分别完成所有 40 个任务，每种方法共 2,000 个 episodes。

这四套属于当前官方 manager 的默认标准评估范围；**不要误称为覆盖全部 130 个 LIBERO tasks**。

另外将 `libero_90` 的 90 个任务列为独立扩展评估：如果当前 checkpoint、数据资产和 evaluation 入口兼容，则按相同协议运行 50 trials/task，并单独报告 LIBERO-90 SR，不能与默认四套直接混成一个未说明口径的数字。

## 6. Full RoboTwin evaluation

使用：

```text
experiments/robotwin/run_robotwin_manager.py
```

不要手写只测试前 12 个任务的循环。

读取原生 `third_party/RoboTwin/task_config/_eval_step_limit.yml` 中全部任务名称，检查完整任务数量，预期覆盖 50 tasks。

每个任务运行官方 manager 的两种 evaluation conditions：

- `demo_clean`
- `demo_randomized`

固定：

- 100 episodes/task/condition；
- H32 / N10 / E24；
- 14-D actions，保留现有 `qpos` action execution；
- 原始 instruction、初始场景、环境随机化和 success detector；
- `instruction_type=unseen` 沿用官方设置，但不要将其误称为 selector 的 unseen-task split。

每个方法完成 50 × 100 × 2 = 10,000 episodes。

三种方法均需完成 **clean SR** 和 **randomized SR**，分别报告，不合并为一个模糊的 SR。

若只有一张 GPU，设置 `MULTIRUN.num_gpus=1`、`MULTIRUN.max_tasks_per_gpu=1`，避免两个模型进程争抢显存。

## 7. True unseen-task analysis

旧 prototype calibration 任务必须明确记录：

- LIBERO：四个 suites 各 task 0、1、2，共 12 个。
- RoboTwin：原 frozen cohort 中记录的 12 个任务，根据 manifest 映射到真实任务名称。

本轮使用**原封不动的 prototype bank**评估其余任务。

因此必须单独统计：

| Benchmark | Calibration-seen tasks | Selector-unseen tasks |
|---|---:|---:|
| LIBERO 四套 | 12 | 28 |
| RoboTwin | 12 | 38 |

注意，unseen 指**没有参与 B_shared prototype calibration**，不是 FastWAM backbone 从未在这些任务上训练。

分别报告 seen、unseen 和 all-task SR，以及相对 Full 的下降。

## 8. Fair pairing and reproducibility

Full 与 B_shared 必须使用相同的：

- Task list 和 task 顺序；
- Episode index；
- 初始化状态或随机场景 seed；
- Language instruction / instruction sampling 设置；
- Policy action-noise seed 或确定性采样协议；
- Checkpoint、normalization stats 和 rollout 超参数。

如果现有 RoboTwin evaluator 不能保证跨方法复现相同初始化场景，则扩展实验日志，记录并重放 seed/scene configuration。不能仅因两个运行都配置了 `seed=42` 就声称逐 episode 严格配对。

允许策略导致后续轨迹自然分叉。这正是 Closed-loop Evaluation 的目的。

## 9. Execution and recovery

先用每个 benchmark 的少量 seen/unseen tasks 做端到端 smoke test，验证 selector、环境和结果统计能够跑通。**Smoke test 只用于发现实现问题，不用其成功率选择预算。**

通过后直接启动完整评估。

完整评估预计包含大量 episodes，因此：

- 使用已有 SCO GPU worker / project environment。
- 每个 method、benchmark、task、condition 使用独立输出路径。
- 实现至少 task-level resumability；尽可能保存 episode-level 进度。
- 已完成且哈希一致的任务不能重复覆盖。
- 缺失任务、失败 worker、未完成 episode 必须显式标记。
- Spot 中断后继续缺失部分，不重新校准，也不改变 seed。
- 汇总脚本不得把未完成任务当作失败 episodes，也不得静默忽略。

目标是获得完整结果，而不是运行一段固定时间后提前宣布完成。

## 10. Required SR reports

每个 benchmark/method/task/condition 保存：

```text
task_name
suite
method
keep
task_seen_by_calibration
episode_id
initial_state_or_scene_seed
policy_seed
success
episode_steps
num_replans
failure_reason
checkpoint_sha
prototype_sha
code_sha
```

RoboTwin 若原生输出只包含 task-level SR，应从 evaluator 增加可审计的 per-episode 记录，不能只保留最后一个浮点数。

最终输出：

```text
results/
  LIBERO_SR.csv
  ROBOTWIN_SR.csv
  PER_EPISODE_RESULTS.csv
  UNSEEN_TASK_SR.csv
  PAIRED_SR_DIFFERENCES.csv
  RUNTIME_PROFILE.csv
  SOURCE_MANIFEST.json
  PROTOTYPE_MANIFEST.json
  COMPLETION.json
  FAILURES.md
  REPORT.md
```

`REPORT.md` 至少包含：

1. Full / B_shared_50 / B_shared_25 的完整 per-suite / per-task SR。
2. RoboTwin clean 和 randomized SR 分表。
3. 每种方法的宏平均任务 SR、总 successes/episodes 和相对 Full 的 SR 差值（百分点）。
4. Calibration-seen 与 selector-unseen 任务分开统计。
5. 相同 episode 条件下的 discordant outcomes，以及按任务分组的 bootstrap 95% CI；不把 episodes 当作独立 task samples。
6. 典型失败任务与相应 rollout logs/videos。
7. 端到端 inference latency、Action-DiT latency 和 selector overhead，单独报告；本轮不据此宣称优化后加速。
8. 所有失败、未完成任务和实验范围限制。

## 11. Acceptance criteria

只有全部满足才能标记 `COMPLETE`：

- 两个 benchmark 的真实环境闭环 policy 均集成成功。
- Full 的 null/control 数值检查通过。
- Frozen pilot B_shared 行为可复现。
- 全部预定方法、任务、conditions 的 episode 数量完整。
- 原型与模型哈希一致，没有测试任务校准泄漏。
- LIBERO 默认四套和 RoboTwin 全任务 SR 已生成。
- RoboTwin clean/random 分别有 SR。
- Seen/unseen SR、配对差异及失败列表均已生成。
- 无静默失败、任务缺失或使用零填充的统计。

**最终交付必须有真实 Closed-loop Success Rate 表，而不是只交付代码、协议或 frozen-state action fidelity。**

如果某个外部资源或运行条件确实阻止完成，保留已完成结果、明确报告阻塞点及剩余任务，不得制造完整 SR 数值。