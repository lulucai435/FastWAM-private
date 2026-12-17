import ast,importlib.util
import numpy as np
from io_utils import ROOT,read,sha
for p in ROOT.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
rows=read(ROOT/'COHORT.json')['rows'];assert len(rows)==120 and len({r['scene_key'] for r in rows})==120
assert sum(r['group']=='rescued' for r in rows)==7 and sum(r['group']=='not_rescued' for r in rows)==11
assert len({r['task'] for r in rows if r['target']})==4
for r in rows:
 assert sha(r['current']['path'])==r['current']['sha256']
 assert sha(r['source97']['path'])==r['source97']['sha256']
 if r['upgrade_source']:assert sha(r['upgrade_source']['path'])==r['upgrade_source']['sha256']
for a in read(ROOT/'SCHEDULES.json')['arms']:
 m=np.array(a['mask'],bool);assert (~m).sum()==a['calls'] and not m[0].any() and not m[1,:3].any()
from analyze import auc,scalar_screen,cluster_scores,fit
assert auc(np.array([0,0,1,1]),np.array([0.,1.,2.,3.]))==1
assert auc(np.array([0,0,1,1]),np.ones(4))==.5
x=np.array([[0.,9.],[1.,9.],[2.,9.],[3.,9.]]);y=np.array([0,0,1,1]);s,j,orient=scalar_screen(x,y,np.array([[0.,-100.],[3.,100.]]));assert j==0 and orient==1 and s[0]<s[1]
state=fit.fit_pca(x,4);before=state['components'].copy();fit.transform_pca(np.array([[999.,999.]]),state);np.testing.assert_array_equal(before,state['components'])
print('PASS: latest labels, scene identities, shared33 eligibility, AUC ties, train-only scalar selection and PCA transform')
