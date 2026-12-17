# E16 pilot 结果：技术链路通过，科学证据仍不足

任务 **`pt-rt34m55o`** 于 2026-09-19 **18:37:25 +08:00** 结束为 SUCCEEDED。
18:28:32 开始，运行 **8 分 53 秒**，零重试；实测 H100 80GB HBM3。

**采集 → 真实 causal-VAE 目标 → 四-seed residual → 统计与对照已全部跑通，并完成只读复核。但这一个 episode 不能证明 future residual 比简单 observation drift 更能判断 action prior 可靠性，也不足以否定该假设。**

## 数据与成本

- `libero_10/task0`：put both the alphabet soup and the tomato sauce in the basket；固定初始状态 0，1 个 episode，任务成功。不是 12-task 全量实验。
- H32/E16/proper-N10，BF16 compiled、seed42；正常 Full policy，每次执行原 action chunk 前缀，R 不影响控制。
- 26 次 planning、411 个实际控制动作（另有初始 30 步等待）；前 25 个 chunk 各执行 16 步，最后执行 11 步后成功终止。
- **25 个连续 transition，100 行四-seed CSV**；终止 chunk 的 4 个预测没有下一次规划标签，明确删失，未补造 transition。
- K4 action-tail RMSE：均值 **0.148729**，中位数 **0.058333**；18/25（72%）满足 e<0.1，7 个 stale。full-overlap16 RMSE 均值 0.181041。不同 E、任务覆盖和样本量，不能直接用这些数值对比旧 E10 的 545-transition 总体结果。
- 正常 Action NFE 共 **260**；额外 probe Video NFE 共 **104**（26×4），探针额外 Action NFE **0**。25 个有效 clip 使用 VAE 编码；离线后处理不再调用 Video/Action DiT。这不是速度收益实验。
- 三阶段耗时分别约 321.0 秒（加载/编译/采集）、53.4 秒（VAE GT）、18.3 秒（分析）；总任务还包括启动和模型资产哈希校验。

## 主要结果

R 取四个 **标量距离的均值**，不是先平均预测再算距离。分类正类为 e<0.1，得分始终为 -R/-drift；没有训练分类器或调阈值。AP 是非插值 average precision，不是梯形 PR 面积。可靠样本占比为 0.72。

| 信号 | Spearman(R,e_K4) | reliable AUROC | reliable AP |
| --- | ---: | ---: | ---: |
| **R_l2（预定主指标）** | **0.256923** | **0.619048** | **0.803787** |
| R_cos | 0.273846 | 0.611111 | 0.812243 |
| R_rel | 0.270769 | 0.611111 | 0.812243 |
| drift_l2 | 0.163846 | 0.714286 | 0.879564 |
| drift_cos | 0.225385 | 0.761905 | 0.901149 |
| drift_rel | 0.230769 | 0.746032 | 0.896081 |

R 的连续误差相关性略高，但三种 metric 的分类 AUROC/AP 都低于对应 drift；不能选择其中一个有利指标就宣称整体优越。

这里只有一个任务，per-task、pooled 和 task-demeaned Spearman 数值相同；task-demeaned 不是额外的一份跨任务证据。三个 R 对 full-overlap16 的 Spearman 分别为 0.351538、0.358462、0.329231；控制匹配 drift 的描述性 partial-rank correlation 分别为 0.310893、0.366844、0.360977。25 个同一 episode 的相关样本不足以据此证明独立增益，不报告 iid 显著性结论。

## 必需对照

### Probe seed 稳定性

R_l2 的单 seed 对四-seed 均值排名 Spearman 为 **0.981538–0.999231**；六组 seed 间排名为 **0.960769–0.996154**。固定 seed0 的 rho=0.234615、AUROC=0.619048、AP=0.802768，与均值接近。R_cos/R_rel 的 seed 对均值相关性分别为 0.980000–0.996154 / 0.986923–0.998462。

因此本 pilot 的排名对 probe noise 较稳定；这不等于排名已具有足够的 prior 可靠性判别能力。

### MI 与标签 shuffle

固定 8 分位箱、128 次 shuffle，单位 nats。25 个样本下原始 histogram MI 有明显有限样本偏差，必须和 shuffle 一起读，不能只看 MI 为正。

| 指标 | 观测 MI | 全局 shuffle 均值 / q95 | 任务内 shuffle 均值 / q95 |
| --- | ---: | ---: | ---: |
| R_l2 | 1.040497 | 1.058488 / 1.206852 | 1.051384 / 1.151400 |
| R_cos | 1.151400 | 1.058537 / 1.151400 | 1.064708 / 1.194769 |
| R_rel | 1.151400 | 1.056640 / 1.151400 | 1.063841 / 1.206852 |

主指标不高于 shuffle 均值；副指标也没有超过两个对照的 q95。这里没有充分的 MI 支持，不据小样本事后修改 bins 或挑选副指标。

### 真正错配 future

每次实际重算 d(prediction_i, GT_j)，i≠j，e_i 固定在预测来源，不是简单打乱现有 R 列。全局/任务内各 32 次；本 pilot 只有一个任务，两类操作的分组等价，随机抽样不同。

| 指标 | 全局错配平均 rho | 任务内错配平均 rho | 全局 / 任务内错配平均 AUROC |
| --- | ---: | ---: | ---: |
| R_l2 | -0.200721 | -0.215216 | 0.453621 / 0.436260 |
| R_cos | -0.230625 | -0.236514 | 0.444692 / 0.429315 |
| R_rel | -0.212957 | -0.227572 | 0.453373 / 0.434524 |

正确配对的弱正相关在错配后消失，均值变成负值，**不是严格归零**。这与真实时间配对有用相容，但单 episode 的时间结构、低样本量及较弱分类效果仍限制解释，不能把它当成独立显著性证明。

## 复核范围

按 `loop-cluster-operations`，核对平台终态之外，还读取了各阶段退出码、真实 worker 硬件、episode/原始 NPZ、CSV、GT latent 与图。

- 204 文件冻结源码和通过的 v2 证据核验通过；9 项完成标记产物哈希、27 个原始 episode/plan 文件、25 个 latent 文件哈希均匹配。
- 逐一检查全部 26 次 planning：seed42 Gaussian、shift5 proper-N10 timestep/delta、proprio、原动作执行前缀、无损双摄像头及帧偏移、四个 probe seeds、sigma1/t1000/slot1、30 层每层 98 个 queries/196 个 keys、Video/Action/text 调用记录与 RNG。
- 25 个 transition 的 +16 endpoint 与下一次 planning 图像逐元素相同；prediction 等于 noise-velocity，且 residual 的预测确实来自前一次 planning。
- 从原始 action tensor 重算 K4/full16 标签；float64 复算对保存 float32 标签最大差 3.23e-8。静态 latent drift 复算一致。
- 从保存的预测和 GT 复算全部 100 行三种 residual；独立用 pairwise-AUC/阈值组 AP/秩相关公式复算六种信号，与报告一致。重新计算全部 seed/MI/错配对照，结果一致。
- 查看了三幅实际散点图，数据/阈值线/坐标正常。收取时没有重跑 GPU 模型；GT 来自本任务已成功执行的 released VAE 阶段，不声称 CPU 复核重新编码了 GT。

机器可读复核：[RESULT_RECHECK.json](RESULT_RECHECK.json)。原 worker 输出、冻结源码、提交和启动记录均保留，没有改写 passed 标记。

## 产物与下一步

输出根目录：`/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1`。

- [四-seed transition CSV](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1/residuals/transitions_by_seed.csv)
- [四-seed 均值 CSV](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1/analysis/transitions_mean4.csv)
- [全部统计与 controls](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1/analysis/summary.json)
- [R vs action-tail 图](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1/analysis/future_residual_vs_tail.png)、[drift 图](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1/analysis/current_drift_vs_tail.png)、[per-task 图](/data/ckpt/FastWAM/audits/20260919_future_prior_e16_pilot_v1/analysis/per_task_future_residual.png)

`PILOT_COMPLETE.json` SHA-256：`723b18ba776475886e108887652b089497cc3a87099db7869c861084afda5e72`。

下一步若继续检验假设，应保持预定协议/阈值/三种指标，用原 12 tasks × 固定 3 个初始状态（36 episodes）获得跨任务数据，包含失败 episode，不按成功补采。该 full 尚未授权或提交，需要单独确认资源。本 pilot 仅通过技术前置条件，**完整 Experiment B / 总目标未完成，不启动 adaptive prior、sigma 或 dynamic N，也不声称加速。**
