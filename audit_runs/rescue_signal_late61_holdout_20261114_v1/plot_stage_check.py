"""Post-run illustration of the fixed first8 score; no new signal selection."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/fastwam-late61-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
old = json.loads((ROOT.parent / 'rescue_signal_late61_probe_20261114_v1/results/LATE61_RESULTS.json').read_text())
new = json.loads((ROOT / 'results/LATE61_HOLDOUT_RESULTS.json').read_text())
groups = [old['states'], [s for s in new['states'] if s['index'] == 0],
          [s for s in new['states'] if s['index'] > 0]]
titles = ['Discovery: 12 selected states', 'Remaining: 10 first-plan states',
          'Remaining: 20 later-plan states']
colors = ['#13795b', '#64748b', '#bb3340']
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True)
for ax, states, title in zip(axes, groups, titles):
    for i, (label, color) in enumerate(zip([1, 0, -1], colors)):
        values = sorted(r['refresh_rms'] for s in states if s['delta_sr'] == label
                        for r in s['rows'] if r['scope'] == 'first8')
        jitter = np.linspace(-.13, .13, len(values)) if len(values) > 1 else np.array([0.])
        if values:
            ax.scatter(i + jitter, values, color=color, s=36, alpha=.85, edgecolor='white', linewidth=.5, zorder=3)
            ax.plot([i-.2, i+.2], [np.median(values)]*2, color=color, lw=2)
        else:
            ax.text(i, .041, 'no cases', ha='center', color='#888888', fontsize=8)
    counts = [sum(s['delta_sr'] == label for s in states) for label in [1, 0, -1]]
    ax.set_xticks(range(3), [f'{name}\nn={n}' for name, n in zip(['Rescue', 'No change', 'Harm'], counts)])
    ax.set_title(title, fontsize=10, pad=12)
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(.039, .076)
    ax.grid(axis='y', alpha=.22)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('Late61 correction RMS (fixed first 8 actions)')
fig.suptitle('The reverse ordering does not persist within the same plan stage', fontsize=12)
fig.text(.5, .015, 'Dots are selected paired states; lines are group medians. No fitted threshold or new rollout success rate.',
         ha='center', fontsize=9, color='#555555')
fig.tight_layout(rect=[0, .055, 1, .93])
fig.savefig(ROOT / 'results/STAGE_STRATIFIED_RMS.png', dpi=180)
fig.savefig(ROOT / 'results/STAGE_STRATIFIED_RMS.svg')
