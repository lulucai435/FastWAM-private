"""Summarize valleys without using the event to choose the search window."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
source = ROOT.parent/"phase_budget_closed_loop_20261125_v1/runs/hanging_mug/search/episodes"
rows = []
for scene in range(1,12):
    episode=json.loads((ROOT/f"scene_{scene:02}.json").read_text())
    assert episode["scene"] == scene
    p=pd.DataFrame(episode["plans"])
    original=json.loads((source/f"{4*(scene-1):04}.json").read_text())
    assert original["case"]["arm"] == "fixed97" and original["case"]["scene_id"] == scene
    assert episode["steps"] == original["steps"] and episode["success"] == original["success"]
    for key in ["input_sha256", "stage_observation_sha256"]:
        assert p[key].tolist() == [plan[key] for plan in original["plans"]]
    states = [plan["stage_observation"] for plan in original["plans"]]
    initial_z = states[0]["object"]["pose"]["p"][2]
    assert p.lift.tolist() == [
        "right_gripper" in obs["object_contact_roles"] and "table" not in obs["object_contact_roles"]
        and obs["object"]["pose"]["p"][2] - initial_z >= .02 for obs in states]
    p["right_contact"]=["right_gripper" in obs["object_contact_roles"] for obs in states]
    p["table_contact"]=["table" in obs["object_contact_roles"] for obs in states]
    p["height_above_initial_cm"]=[100*(obs["object"]["pose"]["p"][2]-initial_z) for obs in states]
    assert np.array_equal(p.plan, np.arange(1,len(p)+1))
    assert np.isfinite(p.cosine).all() and p.cosine.between(-1,1).all()
    p["scene"]=scene
    p["success"]=episode["success"]
    rows.append(p)
plans=pd.concat(rows)
plans.to_csv(ROOT/"plans.csv",index=False)
summary=[]
fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
ax,aligned,scatter,full=axes.flat
common=[]
for scene,p in plans.groupby("scene"):
    p=p.set_index("plan")
    success=bool(p.success.iloc[0])
    event=p.index[p.lift][0] if p.lift.any() else None
    valley=p.loc[24:36,"cosine"].idxmin()
    global_valley=p.cosine.idxmin()
    row=dict(scene=scene,success=success,plans=len(p),event=event,regional_min=valley,
             regional_cosine=p.at[valley,"cosine"],global_min=global_valley,global_cosine=p.cosine.min(),
             right_contact_at_valley=p.at[valley,"right_contact"],table_contact_at_valley=p.at[valley,"table_contact"],
             height_at_valley_cm=p.at[valley,"height_above_initial_cm"])
    color="#007f82" if success else "#bd672d"
    full.plot(p.index,p.cosine,c=color,alpha=.42,lw=1)
    ax.plot(p.loc[20:38].index,p.loc[20:38].cosine,c=color,alpha=.55,lw=1)
    if event is not None:
        ax.scatter(event,p.at[event,"cosine"],color=color,s=17)
        rel=p.cosine.copy()
        rel.index=rel.index-event
        common.append(rel.loc[-5:5].rename(scene))
        aligned.plot(rel.loc[-6:6].index,rel.loc[-6:6],color=color,alpha=.55,lw=1)
        row.update(lag=valley-event,global_lag=global_valley-event,
                   local_delta=rel.loc[[-1,0,1]].mean()-rel.loc[[-5,-4,-3,3,4,5]].mean())
    summary.append(row)
s=pd.DataFrame(summary)
s.to_csv(ROOT/"episodes.csv",index=False)
v=s.dropna(subset=["event"]).copy()
for (event, minimum), sub in v.groupby(["event", "regional_min"]):
    scatter.scatter(event, minimum, color="#37465a", s=28 + 10*len(sub), zorder=3)
    label=", ".join(str(scene) for scene in sub.scene)
    scatter.annotate(label, (event, minimum), xytext=(6,4), textcoords="offset points", fontsize=8)
for i in v.index:
    train=v.drop(index=i)
    v.loc[i,"absolute_error"]=abs(v.at[i,"regional_min"]-train.regional_min.median())
    v.loc[i,"event_relative_error"]=abs(v.at[i,"lag"]-train.lag.median())
v.to_csv(ROOT/"aligned_episodes.csv",index=False)
mean_aligned=pd.concat(common,axis=1)
assert mean_aligned.notna().all().all()
mean_aligned.index.name = "plans_from_first_right_lift"
mean_aligned.to_csv(ROOT/"aligned_cosines.csv")
aligned.plot(mean_aligned.index,mean_aligned.mean(axis=1),c="black",lw=2,label="Episode mean")
aligned.axvline(0,c="#444",ls="--",lw=1)
aligned.legend(frameon=False)
scatter.plot([28,34],[28,34],ls=":",c="#777")
for a,title,x,y in [
    (ax,"Absolute plan, dots mark first lift","Plan","Mean residual cosine"),
    (aligned,"Aligned on each episode's first right-hand lift","Plan relative to lift","Mean residual cosine"),
    (scatter,"P24–36 minima (labels = scene IDs)","First right-hand lift (plan)","Minimum cosine (plan)"),
    (full,"Full trajectories, including failed attempts","Plan","Mean residual cosine"),
]:
    a.set(title=title,xlabel=x,ylabel=y)
    a.spines[["right","top"]].set_visible(False)
fig.suptitle("Hanging mug · fixed97 trajectories     |     teal = success, orange = failure")
fig.savefig(ROOT/"alignment.png",dpi=155)
print(s.to_string(index=False))
print("Spearman",spearmanr(v.event,v.regional_min).statistic)
print("Mean held-out absolute errors",v[["absolute_error","event_relative_error"]].mean().to_dict())
print("Mean local contrast",v.local_delta.mean(),"negative",int((v.local_delta<0).sum()))
def median_range(values):
    return f"{values.median():g}（范围 {values.min():g} 到 {values.max():g}）"

no_event = s[s.event.isna()].scene.tolist()
regional_hits = int((v.lag.abs()<=2).sum())
global_hits = int((v.global_lag.abs()<=2).sum())
lines = [
    "# 挂杯轨迹按右手起提事件对齐",
    "",
    f"11 条冻结的固定 97 轨迹，共 {len(plans)} 个 plan。其中 {len(v)} 条出现起提事件，"
    f"场景 {', '.join(map(str,no_event))} 没有满足判据，保留了整条曲线。",
    "",
    "起提时刻取当前 plan 推理前首次同时观测到右夹爪接触杯子、杯子无桌面接触、杯心比初始高度至少高 2 cm 的采样点。"
    "每个 plan 相隔 8 个控制步，真实物理事件可能发生在两次采样之间。",
    "",
    "按原始关节动作重放，每轮渲染输入、本体与指令的联合 SHA-256，以及完整物理快照 SHA-256 均与原日志一致。"
    "在这些输入上独立运行完整 300 次 block 计算，固定 CPU 初始噪声 seed 42。每层取 10 个去噪步中 45 对不同步的残差余弦，再等权平均 30 层。"
    "诊断输出不参与控制，重放逐条复现了原始终止步数和任务成败。",
    "",
    "## 时间关系",
    "",
    f"- 每条都在相同的 P24–P36 内找最低点，这个窗口在查看本批相似度之前已确定。最低点距起提的有符号偏移中位数为 {median_range(v.lag)} 个 plan，{regional_hits}/{len(v)} 在 ±2 轮内。负数表示谷值先出现。",
    f"- 放宽为全轨迹最低点后，{global_hits}/{len(v)} 落在事件 ±2 轮内。有些失败轨迹长达 113 轮，整轨迹最低点也可能来自失败后的阶段。",
    f"- 在区间最低点的物理快照上，{v.right_contact_at_valley.sum()}/{len(v)} 条已记录右夹爪接触，"
    f"{v.table_contact_at_valley.sum()}/{len(v)} 条仍有杯子与桌面的接触。",
    f"- 起提轮次与区间谷值轮次间的 Spearman 相关为 {spearmanr(v.event,v.regional_min).statistic:.3f}。"
    f"每次留出一个场景，用其他场景谷值轮次的中位数预测，平均绝对误差为 {v.absolute_error.mean():.2f} 轮。"
    f"用该场景起提轮次加其他场景谷值相对偏移的中位数预测，误差为 {v.event_relative_error.mean():.2f} 轮。"
    "两种预测都没有使用留出场景的相似度。",
    f"- 起提附近三轮（−1、0、+1）的均值减去两侧（−5、−4、−3、+3、+4、+5）的均值，"
    f"在 {int((v.local_delta<0).sum())}/{len(v)} 条中为负，场景等权平均差为 {v.local_delta.mean():+.5f}。",
    "",
    "| 场景 | 固定 97 结果 | 起提 plan | P24–36 最低点 | 相对偏移 | 全轨迹最低点 |",
    "|---:|---|---:|---:|---:|---:|",
]
for r in s.itertuples():
    event = "未出现" if pd.isna(r.event) else f"P{r.event:.0f}"
    lag = "—" if pd.isna(r.lag) else f"{r.lag:+.0f}"
    lines.append(f"| {r.scene} | {'成功' if r.success else '失败'} | {event} | P{r.regional_min} | {lag} | P{r.global_min} |")
lines += [
    "",f"场景等权对齐的平均曲线在 −5 至 +5 窗口内最低于相对轮次 {mean_aligned.mean(axis=1).idxmin():+d}。"
    "每轮只记录推理前的状态。统计来自单个任务的这批固定轨迹，不提供变更预算后的成功率或因果效应。",
    "", "[对齐图](alignment.png) · [逐 plan 数据](plans.csv) · [按场景汇总](episodes.csv) · [事件对齐明细](aligned_cosines.csv) · [预设比较口径](design.json)",
]
(ROOT/"REPORT_ZH.md").write_text("\n".join(lines)+"\n")
