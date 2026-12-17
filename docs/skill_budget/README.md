# FastWAM 技能动态预算实验交接

**先读 [V2 研究方案](SKILL_BUDGET_V2_ZH.md)**。目标是测量只在完整技能区间内提高动作去噪预算，能否比全程 68 和随机升档获得更高的任务成功率。计划覆盖 3 类技能、10 个任务、每任务 100 个初态、7 组，共 7,000 条。计划版本已归档，当前实现见 [V2 运行记录](../../audit_runs/skill_budget_v2_20261217/README_ZH.md)。换机请先看 [安装脚本](../../setup/skill_budget/README.md)。

[旧实验与换机说明](HANDOVER_SKILL_ZH.md) 的第 7 节列出候选任务，第 8 节说明环境依赖。旧版只支持两个交接任务，最多连续加算三轮。已有 13 条记录，其中两个初态完成五组配对，不能用于判断 V2 的效果。

## 换机后先验证快照

[下载轻量交接包](FastWAM_skill_v2_handoff.zip)。包含两版文档、旧实验脚本、任务源码快照、共享相似度表、场景及已有结果。不含模型、GPU 编译缓存、完整仿真环境和资产。仅重算报告需要 Python 和 NumPy，无需 GPU。

在仓库根目录执行以下命令，输出写入新的临时目录。

```bash
archive=docs/skill_budget/FastWAM_skill_v2_handoff.zip
work=$(mktemp -d)
python -m zipfile -e "$archive" "$work"
cd "$work/handover_dose1000_20261216_v1"
python -B report.py
head -3 PROGRESS_ZH.md
```

预期为 13/1000 条记录、2/200 个完整初态。旧版运行脚本包含原机器的绝对路径和硬件检查，勿直接用来启动 V2。

## 后续实施

1. 使用包内的 shared50.npy 和原算法补齐 200、250 两档。保留 [旧执行表](SCHEDULES.json) 作为参照。
2. 在新目录实现完整窗口、按物体实例识别接触、按压和末端对齐检测，并添加随机 300 对照。
3. 用独立轨迹标定规则，检查干预前缀及实际加算轮数，冻结配置后再跑新初态。

若旧文档和 V2 方案的预算档位、样本量或窗口限制不同，以 V2 方案为准。
