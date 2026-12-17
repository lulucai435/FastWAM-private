# FastWAM 私有代码快照

[FastWAM V2 换机指南｜按机器现状选择下载内容](setup/skill_budget/README.md)

本仓库保留 FastWAM 上游 main 至 7faa711 的历史、本地交接提交 3f65478，以及 2026-12-17 工作区的研究代码与未提交改动。它是独立私库，运行中的集群作业不会自动同步状态。

- [技能预算交接入口](docs/skill_budget/README.md)和 [V2 设计](docs/skill_budget/SKILL_BUDGET_V2_ZH.md)保留了实验启动前的设计记录。
- [V2 已提交的实现与运行说明](audit_runs/skill_budget_v2_20261217/README_ZH.md)记录实际配置。请以此处的实现为准。目录下的进度文件是迁移时快照。
- [动作原语实验交接](audit_runs/fastwam_acceleration_plan_20261125_v1/ACTION_PRIMITIVE_HANDOFF_ZH.md)记录早期设计。

## 换机注意事项

保留了实验源码、配置、共享表、参考执行表和轻量交接包。数据集、发布权重、仿真资产、依赖环境、编译产物、批量运行结果、密钥和个人配置未复制。需要另行恢复这些运行依赖。部分代码和校验清单引用 /data/code/FastWAM 和原有共享存储。新机器上应先检查路径、硬件和依赖。不要直接覆盖原作业的输出或校验清单。

在安装 NumPy 的环境下可从仓库根目录运行以下离线测试。

```bash
python -B audit_runs/skill_budget_v2_20261217/test_windows.py
```

原项目 .gitignore 忽略 audit_runs/。已跟踪的脚本仍可正常修改，新脚本需要按文件显式 git add -f。请勿整体加入运行目录。
