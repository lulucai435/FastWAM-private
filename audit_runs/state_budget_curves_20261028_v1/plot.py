"""Reproduce per-state cache-budget curves from sealed offline measurements."""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/fastwam-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'budget_indicators_20261028_v1'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

budgets = np.array(read(SOURCE / 'PROTOCOL.json')['budgets'])
rows, errors, pins = [], [], {}
manifest_hash = sha(SOURCE / 'MANIFEST.json')
for folder in sorted((SOURCE / 'collected/world/test').iterdir()):
    if not folder.is_dir(): continue
    complete = read(folder / 'COMPLETE.json')
    assert complete['manifest_sha256'] == manifest_hash
    for filename, digest in complete['files'].items():
        p = folder / filename
        assert sha(p) == digest, p
        pins[str(p)] = digest
    state = read(folder / 'STATE.json')['input']
    assert state['observation_sha256'] == complete['input_sha256']
    with np.load(folder / 'arrays.npz') as a:
        action, ref = a['normal_actions'], a['reference']
        assert action.shape == (8, 32, 14) and ref.shape == (32, 14)
        err = np.sqrt(np.mean((action[:, :8] - ref[None, :8]) ** 2, axis=(1, 2)))
    rows.append(state)
    errors.append(err)
e = np.stack(errors)
assert e.shape == (142, 8) and np.isfinite(e).all() and (e[:, 0] == 0).all()
published = read(SOURCE / 'evaluation/world/RESULTS.json')
for j, b in enumerate(budgets):
    assert np.isclose(e[:, j].mean(), published['methods'][f'fixed{b}']['mean_rmse8'], rtol=1e-6)

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
colors = plt.get_cmap('tab20')(np.arange(12))
fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
for i, row in enumerate(rows):
    axes[0].plot(budgets, e[i], color=colors[row['task_index']], alpha=.24, lw=.85)
axes[0].plot(budgets, e.mean(0), color='black', marker='o', lw=2.3, label='Mean of 142 states')
axes[0].set(title='Every state: absolute action error', ylabel='Normalized action RMSE (first 8 actions)')
axes[0].legend()
ratio = e[:, 1:] / e[:, 3, None]
for i in range(len(rows)):
    axes[1].plot(budgets[1:], ratio[i], color=colors[rows[i]['task_index']], alpha=.20, lw=.8)
axes[1].plot(budgets[1:], np.median(ratio, axis=0), color='black', marker='o', lw=2.3, label='Median ratio')
axes[1].axhline(1, color='grey', ls=':', lw=1)
axes[1].set(yscale='log', title='Each state relative to its own Global50', ylabel='RMSE / same-state Global50 RMSE (log scale)')
axes[1].legend()
for ax in axes:
    ax.set_xlabel('Nominal cache budget (%)')
    ax.set_xticks(budgets)
    ax.grid(alpha=.18)
fig.suptitle('FastWAM | 142 recorded states, 12 tasks | Same input and initial noise', fontsize=14)
fig.savefig(ROOT / 'overview.png', dpi=180)
fig.savefig(ROOT / 'overview.pdf')
plt.close(fig)

fig, axes = plt.subplots(3, 4, figsize=(15, 10), sharex=True, sharey=True, constrained_layout=True)
for task, ax in enumerate(axes.flat):
    selected = [i for i, r in enumerate(rows) if r['task_index'] == task]
    for i in selected:
        ax.plot(budgets, e[i], marker='.', alpha=.65, lw=1, label=f"frame {rows[i]['frame_index']}")
    ax.set_title(f'Task {task} | episode {rows[selected[0]]["episode_index"]} | n={len(selected)}')
    ax.set_xticks([0, 25, 50, 60, 75]); ax.grid(alpha=.2)
fig.supxlabel('Nominal cache budget (%)'); fig.supylabel('Normalized action RMSE (first 8 actions)')
fig.suptitle('All states grouped by task (shared axes; no state selection)', fontsize=15)
fig.savefig(ROOT / 'by_task.png', dpi=160); fig.savefig(ROOT / 'by_task.pdf'); plt.close(fig)

with PdfPages(ROOT / 'every_state.pdf') as pdf:
    for start in range(0, len(rows), 12):
        fig, axes = plt.subplots(3, 4, figsize=(14, 10), sharex=True, sharey=True, constrained_layout=True)
        for ax, i in zip(axes.flat, range(start, start + 12)):
            if i >= len(rows): ax.set_visible(False); continue
            r = rows[i]
            ax.plot(budgets, e[i], marker='o', ms=3)
            ax.set_title(f"State {r['id']} | task {r['task_index']}\nepisode {r['episode_index']}, frame {r['frame_index']}")
            ax.set_ylim(0, float(e.max()) * 1.05)
            ax.set_xticks([0, 25, 50, 60, 75]); ax.grid(alpha=.2)
        fig.supxlabel('Nominal cache budget (%)'); fig.supylabel('Normalized action RMSE (first 8 actions)')
        fig.suptitle(f'Individual states {start}–{min(start+11, len(rows)-1)} | common linear y-axis')
        pdf.savefig(fig); plt.close(fig)

with (ROOT / 'per_state.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['state_id', 'task_index', 'episode_index', 'frame_index', 'nominal_budget', 'actual_layer_calls', 'rmse8'])
    calls = read(SOURCE / 'SCHEDULES_normal.json')['calls']
    for i, r in enumerate(rows):
        for j, b in enumerate(budgets):
            writer.writerow([r['id'], r['task_index'], r['episode_index'], r['frame_index'], b, calls[j], float(e[i,j])])
summary = dict(states=len(rows), tasks=12, budgets=budgets.tolist(), calls=calls,
    metric='Per-state RMSE of normalized predicted first 8 action time steps x 14 dimensions versus eager Full; same observation and initial noise.',
    limitations=['Reused exploratory test episodes; not fresh blind validation.', 'One recorded episode per task; states within an episode are correlated.', 'Connecting lines are visual guides; unmeasured budgets are not interpolated measurements.', 'Nominal budget differs from actual skipped fraction because protected prefix layers are computed.', 'RMSE is not a validated success/safety threshold; no closed-loop SR or timing measured here.'],
    statistics={str(b):dict(mean=float(e[:,j].mean()), minimum=float(e[:,j].min()), maximum=float(e[:,j].max()),
        quantiles_10_50_90=np.quantile(e[:,j],[.1,.5,.9]).tolist(),
        states_no_worse_than_own_global50=int((e[:,j] <= e[:,3]).sum()),
        ratio_to_own_global50_min_median_max=[float(v) for v in (np.min(e[:,j]/e[:,3]),np.median(e[:,j]/e[:,3]),np.max(e[:,j]/e[:,3]))]) for j,b in enumerate(budgets)})
(ROOT / 'SUMMARY.json').write_text(json.dumps(summary, indent=2)+'\n')
(ROOT / 'PROVENANCE.json').write_text(json.dumps(dict(source_manifest_sha256=manifest_hash, source_files=pins, script_sha256=sha(Path(__file__)), outputs={p.name:sha(p) for p in ROOT.iterdir() if p.suffix in ('.png','.pdf','.csv')}, mean_rmse_matches_published_results=True), indent=2)+'\n')
print(json.dumps(summary, indent=2))
