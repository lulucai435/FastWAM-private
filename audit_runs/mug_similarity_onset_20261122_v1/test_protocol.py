import ast
import numpy as np
from common import ROOT,read,cases,load_baseline,load_reused,canonical_pair,budget_for
from selection import select_onset
for p in ROOT.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
rows=cases('hanging_mug');assert len(rows)==24
assert sum(c['execution']=='new' for c in rows)==23
for c in rows:
 canonical_pair('hanging_mug',c['case_id']);base=load_baseline(c)
 assert len(base['plans'])==113 and not base['success']
 budgets=[budget_for(c,i) for i in range(113)]
 assert budgets.count(165)==c['width']
 assert sum(budgets)==113*97+68*c['width']
 if c['execution']=='reused':assert load_reused(c)['success'] is False
for s in read(ROOT/'SELECTION.json')['selections']:
 assert s['onset_plan1']<s['valley_plan1'] and s['stable_end_plan1']<s['onset_plan1']
 assert s['stable_mean']>=s['onset_similarity']+.005 and s['stable_range']<=.015 and s['stable_max_change']<=.006
 rr={c['name']:c for c in rows if c['scene_id']==s['scene']}
 for a,b in [('onset_single','stable_single'),('onset_three','stable_three'),('onset_through_valley','stable_duration_matched')]:assert rr[a]['width']==rr[b]['width']
# Synthetic edge: stable high segment followed by a sustained decline.
x=np.array([.95]*18+[.949,.944,.940,.930,.920,.91,.90,.89,.90,.91,.92,.93])
s=select_onset(x,26);assert s['onset_plan1']==20 and s['duration']==7
# Flat trajectory must not invent an onset.
try:select_onset(np.ones(30),26)
except AssertionError:pass
else:raise AssertionError('Flat input fabricated onset')
print('PASS: paired scenes, external baselines, exact reused window, matched budgets, onset and stable constraints')
