import ast
from common import ROOT,cases,canonical_pair,load_baseline,load_reused,budget_for
for p in ROOT.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
rows=cases('hanging_mug');assert [c['scene_id'] for c in rows]==[1,2,8,9]
assert sum(c['execution']=='new' for c in rows)==3
for c in rows:
 canonical_pair('hanging_mug',c['case_id']);b=load_baseline(c);assert not b['success']
 budgets=[budget_for(c,i) for i in range(113)]
 assert [i+1 for i,b in enumerate(budgets) if b==165]==[12,13,14]
 assert sum(budgets)==97*113+204
 if c['execution']=='reused':
  r=load_reused(c);assert r['success'] and r['high_plans']==3 and r['replans']==40
print('PASS: all four identical windows; baseline identities; scene2 replay provenance; 204 extra calls')
