"""Plot original residual cosine similarities, independent of any execution mask."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/fastwam_similarity_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
mask = np.triu(np.ones((10, 10), dtype=bool), 1)
groups = {}
rows = []
layer_rows = []
for receipt in sorted((ROOT / 'states').glob('*/COMPLETE.json')):
    state = json.loads((receipt.parent / 'METRICS.json').read_text())['state']
    with np.load(receipt.parent / 'DATA.npz') as data:
        sim = data['cosine'].astype(np.float64)
    assert sim.shape == (30, 10, 10) and np.isfinite(sim).all()
    layer_means = sim[:, mask].mean(axis=1)
    adjacent = np.diagonal(sim, offset=1, axis1=1, axis2=2).mean(axis=1)
    row = dict(task=state['task_index'], episode=state['episode_index'],
               plan=state['plan_index'], frame=state['frame_index'],
               mean_cosine=float(layer_means.mean()),
               adjacent_mean_cosine=float(adjacent.mean()))
    rows.append(row)
    groups.setdefault(row['episode'], []).append((row, layer_means))
    for layer in range(30):
        layer_rows.append(dict(task=row['task'], episode=row['episode'],
                               plan=row['plan'], frame=row['frame'], layer=layer+1,
                               mean_cosine=float(layer_means[layer]),
                               adjacent_mean_cosine=float(adjacent[layer])))
assert len(rows) == 457 and len(groups) == 12
rows.sort(key=lambda r: (r['episode'], r['plan']))
for entries in groups.values():
    entries.sort(key=lambda x: x[0]['plan'])
    assert [r['plan'] for r, _ in entries] == list(range(1, len(entries)+1))
for filename, records in [('ALL_PLANS_RAW_SIMILARITY.csv', rows),
                          ('ALL_PLANS_LAYER_SIMILARITY.csv', layer_rows)]:
    with (OUT / filename).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

for metric, filename, label in [
    ('mean_cosine', 'all_plans_similarity', 'Mean cosine: all 45 distinct step pairs'),
    ('adjacent_mean_cosine', 'all_plans_adjacent_similarity', 'Mean cosine: 9 adjacent step pairs'),
]:
    fig, axes = plt.subplots(4, 3, figsize=(15, 12), sharey=True)
    all_values = [r[metric] for r in rows]
    pad = (max(all_values) - min(all_values)) * .08
    for ax, (episode, entries) in zip(axes.flat, sorted(groups.items())):
        rr = [r for r, _ in entries]
        x = [r['plan'] for r in rr]
        y = [r[metric] for r in rr]
        ax.plot(x, y, color='#2468a2', linewidth=1.6, marker='.', markersize=4)
        ax.scatter(x[0], y[0], color='#d85227', s=45, zorder=3, label='First input')
        ax.axhline(y[0], color='#d85227', alpha=.4, linewidth=.8, linestyle=':')
        ax.set_title(f"Task {rr[0]['task']} | episode {episode} | {len(rr)} inputs")
        ax.set_xlabel('Offline plan index (frames 0, 8, 16, ...)')
        ax.set_ylabel('Residual cosine similarity')
        ax.set_ylim(min(all_values)-pad, max(all_values)+pad)
        ax.set_xlim(.5, len(rr)+.5)
        ax.grid(alpha=.2)
    fig.suptitle(label + '\n30 layers equally weighted; diagonal excluded; fixed noise seed 42', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(OUT / (filename+'.png'), dpi=180)
    fig.savefig(OUT / (filename+'.pdf'))
    plt.close(fig)

fig, axes = plt.subplots(4, 3, figsize=(15, 12), layout='constrained')
vmin = min(float(values.min()) for entries in groups.values() for _, values in entries)
vmax = max(float(values.max()) for entries in groups.values() for _, values in entries)
for ax, (episode, entries) in zip(axes.flat, sorted(groups.items())):
    matrix = np.stack([v for _, v in entries], axis=1)
    im = ax.imshow(matrix, origin='lower', aspect='auto', cmap='viridis',
                   vmin=vmin, vmax=vmax, extent=(.5, len(entries)+.5, .5, 30.5))
    ax.set_title(f"Task {entries[0][0]['task']} | episode {episode}")
    ax.set_xlabel('Offline plan index')
    ax.set_ylabel('Layer (1-30)')
fig.colorbar(im, ax=axes, label='Mean cosine across 45 distinct step pairs', shrink=.75)
fig.suptitle('Layer-by-plan residual similarity | common color scale | fixed noise seed 42')
fig.savefig(OUT / 'all_plans_layer_heatmap.png', dpi=180)
plt.close(fig)

summary = []
for episode, entries in sorted(groups.items()):
    rr = [r for r, _ in entries]
    low = min(rr, key=lambda r:r['mean_cosine'])
    high = max(rr, key=lambda r:r['mean_cosine'])
    summary.append(dict(task=rr[0]['task'], episode=episode, count=len(rr),
                        first=rr[0]['mean_cosine'], second=rr[1]['mean_cosine'],
                        minimum_plan=low['plan'], minimum=low['mean_cosine'],
                        maximum_plan=high['plan'], maximum=high['mean_cosine'],
                        first_is_minimum=low['plan']==1))
(OUT/'CURVES_SUMMARY.json').write_text(json.dumps(summary, indent=2)+'\n')
lines = ['# 每一次 plan 的原始相似度曲线', '',
         '12 条原标定数据集轨迹、457 个输入点。每 8 帧取一次，plan 1 对应 frame 0。这里是数据集离线输入序号，并非固定 97 闭环执行后的状态。所有输入使用同一个初始噪声 seed 42。', '',
         '每次输入有 30 张 10×10 残差余弦相似度表。主曲线对每张表的 45 个不重复、非对角线元素求平均，再对 30 层等权平均。辅助曲线只使用 9 个相邻去噪步对。没有使用调度表或预算优化得分。各子图使用相同纵轴，橙色点和虚线标记第一次输入。', '',
         '![全部去噪步对](all_plans_similarity.png)', '',
         '![相邻去噪步对](all_plans_adjacent_similarity.png)', '',
         '![每层随 plan 变化](all_plans_layer_heatmap.png)', '',
         '|任务|episode|输入点数|第一次|第二次|最低值位置|最低值|最高值位置|最高值|',
         '|---|---|---|---|---|---|---|---|---|']
for r in summary:
    lines.append(f"|{r['task']}|{r['episode']}|{r['count']}|{r['first']:.6f}|{r['second']:.6f}|{r['minimum_plan']}|{r['minimum']:.6f}|{r['maximum_plan']}|{r['maximum']:.6f}|")
lines += ['', f"第二次平均相似度高于第一次：{sum(r['second']>r['first'] for r in summary)}/12；第一次为整条轨迹最低值：{sum(r['first_is_minimum'] for r in summary)}/12。", '',
          '该统计衡量去噪过程中残差方向的一致性；不能直接推导最优预算或任务成功率。当前每个任务只有一条轨迹，尚不能区分任务效应和初始状态效应。', '',
          '[逐 plan 数值](ALL_PLANS_RAW_SIMILARITY.csv) · [逐层数值](ALL_PLANS_LAYER_SIMILARITY.csv)']
(OUT/'ALL_PLANS_REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary, indent=2))
