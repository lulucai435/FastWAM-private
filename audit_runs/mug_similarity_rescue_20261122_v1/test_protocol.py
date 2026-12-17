import ast
import numpy as np
from common import ROOT,read,sha,canonical_pair,source_control,masks,budget_for
from selection import select_windows
for p in ROOT.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
rows=read(ROOT/'CASES.json')['tasks']['hanging_mug']
assert [r['scene_id'] for r in rows]==[1,2,8,9]
for r in rows:
 canonical_pair('hanging_mug',r['case_id']);h=source_control(r)
 assert h['episode_id']==r['scene_id'] and h['scene_seed']==r['scene_seed']
 assert all(budget_for(r,i)==97 for i in range(113))
for b,a in masks().items():assert b in (97,165) and (~np.asarray(a['mask'],bool)).sum()==b
# The earliest low local minimum wins even if a later trough is deeper.
x=np.array([.80,.95,.96,.94,.85,.94,.96,.95,.97,.94,.96,.94,.70,.94,.95,.93,.95,.94,.95,.94])
s=select_windows(x);assert s['valley_plan1']==5,s
assert abs(s['ordinary_plan1']-s['valley_plan1'])>2
for name,start,width in s['windows']:
 c=dict(kind='window',start=start,width=width)
 counts=[budget_for(c,i) for i in range(len(x))]
 assert counts.count(165)==width and sum(counts)==97*len(x)+68*width
# Plateaus, monotonic input and endpoint minima still produce legal disjoint windows.
for x in [np.ones(20),np.arange(20,dtype=float),-np.arange(20,dtype=float)]:
 s=select_windows(x);assert len(s['windows'])==5
 assert all(0<=start and start+width<=len(x) for _,start,width in s['windows'])
print('PASS: scene identities, mask counts, earliest-low rule, control separation, window budgets and boundaries')
