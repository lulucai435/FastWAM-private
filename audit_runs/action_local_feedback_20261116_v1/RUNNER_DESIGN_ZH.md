# 原始候选动作的短窗物理重放

本采集器只支持 `handover_block` 与 `hanging_mug` 的有历史状态。每个候选/重复使用新 Python 进程，从原始 canonical scene 重放相同实际动作前缀，然后执行所选来源候选的前 8 个动作。它不加载 WAM 模型或 checkpoint，不重新预测动作，不继续完整 rollout。

## 来源与环境

`SOURCE_CASES.json` 保留质量实验的来源 row schema。采集器逐项验证 low/high 来源 episode、实际动作 NPZ、输入 payload、动作数组与 SHA；两条轨迹在当前 plan 之前的预算、输入与完整预测动作必须相同。当前动作也必须与 case 中的 actual source action 完全相同。

source episode 的 `config.json` 决定原始任务配置、统计量和处理器配置，episode 的 `pair_path` 决定 seed、instruction、setup RNG 与 rollout RNG。固定复用原始 source 的 `robotwin_root`，不使用新 cluster 场景。重放前恢复 setup RNG，调用原生 `setup_demo`，核对初始三个相机原图、命令 proprio 和全部 actor pose 与 canonical JSON 完全相同，再恢复 rollout RNG。

历史高分支的部分早期 NPZ 未保留。此时仍严格校验高分支完整 episode 中的动作数组、动作 SHA、输入 payload SHA 和预算与低分支一致，再使用实际存在且通过哈希验证的低分支 NPZ 重放共同前缀。缺失路径和原记录 SHA 显式保存在结果中。低分支前缀 NPZ 及当前 low/high 两个候选 NPZ 必须存在，不能用此例外绕过当前状态来源核验。

只实例化原生 `cfg.data.train.processor`。动作反归一化调用原生 `_denormalize_action` 的 CPU float32 计算；不把 `(x-offset)/scale` 改写成代数近似。输入图像预处理使用与原始部署相同的 CUDA BF16 张量运算，proprio 使用原生 CPU 处理器；没有网络前向。每个 prefix plan 和分支状态均与来源保存的完整 normalized image/proprio/prompt 做逐位相等检查。任何差异都报错，不自动放宽容差。

保持原生每个 action 之前一次 `get_obs` 的调用节奏。唯一不需要的输出为 ffmpeg 视频编码；关闭视频路径不改变物理步、渲染更新或成功判断。真实执行仍调用未经修改的 `env.take_action(..., action_type='qpos')`。

## 记录与边界

`TelemetryRecorder` 在 prefix 和 candidate 期间代理 scene.step 和 TOPP。prefix 保存计数/动作规划诊断，candidate 保存每个物理步的完整 trace。`PRESTATE.json` 是检查来源输入之后、候选执行之前的物理状态；`POSTSTATE.json` 为本候选执行结束的状态。严格跨分支/重复物理匹配由 root 分析器执行，不能只凭图像一致宣称完整状态一致。

8 个动作可能产生不同数量的物理步；原生成功会提前结束。记录请求动作数 8、实际启动数、物理步和物理秒数；不为凑齐 8 步继续推进终止状态，不追加 settle 时间。原生几何成功不等于持续挂稳。

每个输出目录包含 `ACTIONS.npz`（normalized 与 denormalized 实际动作）、`CANONICAL_CHECK.json`、`OBSERVATION_CHECKS.json`、`PRESTATE.json`、`POSTSTATE.json`、遥测 `TRACE.jsonl.gz/ACTIONS.json/SUMMARY.json` 和 `COMPLETE.json`。出错写 `FAILURE.json`，可行时另保存 `PARTIAL_STATE.json` 和已采 trace。重复或失败重试须换输出目录，防止混入同一个结果。

正常运行强制要求 root 的 `MANIFEST.json` 封存采集器、遥测、cases 和所有直接重放来源。`--preflight` 是明确的运行环境检查：仅重放 prefix 并校验分支输入，不执行当前候选，写 `PREFLIGHT_COMPLETE.json`，不产生候选 `COMPLETE.json`；可在尚无主 manifest 时使用，但每个来源仍须符合 `SOURCE_CASES.json` 的固定哈希。

入口示例（GPU 环境由 root wrapper 设置）：

```sh
python collect.py --cases SOURCE_CASES.json --state-id STATE_ID --arm low --output NEW_DIRECTORY
```

同预算独立重复用于量化重放误差，不把终局 SR 或候选预算变成局部标签。该采集器不训练模型，也不推断抓持质量阈值。
