# 旧计划参考动作审计

仅检查已有来源文件与动作对齐；没有 GPU 推理、模型拟合、模拟器分叉或新增成败标签。

42 个旧状态中，32 个有上一 plan，全部通过审计；10 个 p0 不纳入主指标。32 个状态来自 5 个 scene。

| 场景组 | history 状态数 |
|---|---:|
| handover_block/3 | 8 |
| hanging_mug/0 | 4 |
| hanging_mug/3 | 4 |
| hanging_mug/8 | 1 |
| hanging_mug/9 | 15 |

**23 个状态的共同前缀全为 97；9 个共同前缀含 165，且紧邻上一 plan 为 165。** 后者为 handover_block/3 的 p1 以及 hanging_mug/9 的八个窗口第二 plan，不能当成纯 97 轨迹。每条保留完整 prefix_budget_sequence。

## 动作来源与时间对齐

每条 previous descriptor 的路径、文件 SHA、input payload SHA 与当前 low episode 中 p−1 的记录完全一致；NPZ 的 action/proprio 与 episode 数组逐元素一致，完整 action bytes SHA 一致。当前 97 来源动作也与冻结 FEATURES.npz 的 source_action97 完全一致。两分支 p 前的全部 input/action/budget/mask 一致，当前观测 payload 一致。所有来源文件已写入 source_files，未复制或重命名旧标签。

零基索引：当前动作取 current[:8]，参考取 previous[8:16]，均为 float32 的 8×14 数组。部署代码只把每次预测的前 8 个动作加入执行队列，队列空后才重新规划，因此两片段对应相同接下来八个高层动作位置。previous[8:16] 是上一计划的未执行预测片段；它没有在当前状态执行过。八个动作不是固定物理时长。

## 归一化与坐标

实际 policy 链接到 next_wam_20261022_v1/fastwam_source/experiments/robotwin/fastwam_policy/deploy_policy.py。_infer_action_chunk() 先得到模型 normalized action，保存来源动作后经 _denormalize_action() 的 normalizer.backward()，最终 step() 用 action_type="qpos" 执行。配置链为 sim_robotwin.yaml → task/robotwin_uncond_3cam_384_release_1e-4.yaml → task/robotwin_uncond_3cam_384_1e-4.yaml → data/robotwin.yaml。

robotwin processor 明确设置 use_stepwise_action_norm=False、norm_default_mode="z-score"、action_state_transforms=null，未配置 delta_action_dim_mask；同一 episode 使用同一 stats。故参考与当前动作使用同一组逐坐标全局归一化参数，slice8:16 无需变换成 slice0:8 的另一套统计，也无需根据当前 proprio 重基准。不是物理坐标，不能与 normalized proprio 直接相减解释为物理误差。配置链、部署代码、normalizer 实现和实际 stats JSON 均固定 SHA；来源清单中原有冻结 SHA 的文件额外验证一致。

## 探针的可用范围

评分时保持当前状态、prefix/world 表征及历史元数据完全不变，只把 action 输入从 current97[:8] 换成 previous[8:16]；不要把上一 plan 的世界/状态表征也换进来。使用 q(current,a97)−q(current,a_previous_tail)，负值作为待验证的获取规则，不读取当前 a165 决定是否获取。

参考片段必须保持无标签，不加入质量监督或 pair loss；不能继承上一 episode、当前 97 或当前 165 的成功标签。源 JSON 只是为了 provenance 链接已有 episode，并不表示参考片段的结果已知。p0 缺参考直接排除，不填零或自参照。

同坐标、因果可用不等于已验证有效：参考来自更远预测位置，可能偏离 q 的训练动作分布；负分差也可能来自模型外推，并不证明当前动作真的变差。此批是已选择的历史开发数据，只有 5 个 history scene；仍需按 scene 分组留出，并分别报告纯 97/含历史 165 的结果，不能称为闭环 SR 改进。

## 逐条可审计索引

| state_id | 当前 p | 上一预算 | 前缀含 165 |
|---|---:|---:|---|
| handover_block_0003_p0005_e0124d318ee8b5b82865 | 5 | 97 | 否 |
| handover_block_0003_p0010_794c1ef45002ed3fbfb5 | 10 | 97 | 否 |
| handover_block_0003_p0015_e5463a0d590257822ff9 | 15 | 97 | 否 |
| handover_block_0003_p0021_0cd764b922074451d3ef | 21 | 97 | 否 |
| handover_block_0003_p0026_14d5d7137a8b6225b38b | 26 | 97 | 否 |
| handover_block_0003_p0031_1e1af1d21277e20167da | 31 | 97 | 否 |
| handover_block_0003_p0036_d22b6d35a3bbaf1a239f | 36 | 97 | 否 |
| handover_block_0003_p0001_17e4c5a03b2322d9de46 | 1 | 165 | 是 |
| hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb | 6 | 97 | 否 |
| hanging_mug_0009_p0006_ec77de6b4baacb148dbf | 6 | 97 | 否 |
| hanging_mug_0009_p0011_d4d28ade14649f8b8f90 | 11 | 97 | 否 |
| hanging_mug_0009_p0017_afec1920fc7ad7e8bbec | 17 | 97 | 否 |
| hanging_mug_0009_p0023_d4691604d885ec0e99a3 | 23 | 97 | 否 |
| hanging_mug_0009_p0029_0dffa8abceff20d4ab67 | 29 | 97 | 否 |
| hanging_mug_0009_p0034_cb13cd0f51cb83ed22d5 | 34 | 97 | 否 |
| hanging_mug_0009_p0040_27252c2417a1427f6b00 | 40 | 97 | 否 |
| hanging_mug_0009_p0001_0e9a955cd0226f148cfe | 1 | 165 | 是 |
| hanging_mug_0009_p0007_1d12006647f5c343a3c6 | 7 | 165 | 是 |
| hanging_mug_0009_p0012_815f097f10a900c646e4 | 12 | 165 | 是 |
| hanging_mug_0009_p0018_f2fd443c4e249bc52120 | 18 | 165 | 是 |
| hanging_mug_0009_p0024_591aa2be398e56d312eb | 24 | 165 | 是 |
| hanging_mug_0009_p0030_4fe0357889311bb80fff | 30 | 165 | 是 |
| hanging_mug_0009_p0035_d927240f774b95783727 | 35 | 165 | 是 |
| hanging_mug_0009_p0041_2836bdca95ca5833381d | 41 | 165 | 是 |
| hanging_mug_0000_p0001_235b1dd09152d8c5e546 | 1 | 97 | 否 |
| hanging_mug_0000_p0010_3980cc3ac26eb6255c3f | 10 | 97 | 否 |
| hanging_mug_0000_p0020_7704e0ac16cc59419cbd | 20 | 97 | 否 |
| hanging_mug_0000_p0029_a68b27f6e30ac3a0aa58 | 29 | 97 | 否 |
| hanging_mug_0003_p0001_5dc037064ef13edc8d15 | 1 | 97 | 否 |
| hanging_mug_0003_p0010_31eeae9a93254e190f94 | 10 | 97 | 否 |
| hanging_mug_0003_p0021_31cfdc343c7476bff1aa | 21 | 97 | 否 |
| hanging_mug_0003_p0032_416a5204608105893c7d | 32 | 97 | 否 |

输出 REFERENCE_CASES.json 固定 232 个来源文件 SHA；reference_action_sha256 对连续 float32、8×14 字节计算。当前报告不包含任何新成功标签或实验效果结论。
