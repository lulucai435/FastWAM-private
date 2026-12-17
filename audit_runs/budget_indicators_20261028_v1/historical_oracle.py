"""Retrospective headroom on existing compiled data; not a new selector result."""
import numpy as np
from experiment import *
from analysis import oracle,summary,costs

def main():
    parent=DYNAMIC/'jobs/test';actions=[];pins={}
    for b in BUDGETS:
        p=parent/f'budget_{b}';r=read(p/'COMPLETE.json')
        assert r['manifest_sha256']==sha(DYNAMIC/'MANIFEST.json')
        assert sha(p/'sweep.npz')==r['files']['sweep.npz']
        pins[str(p/'sweep.npz')]=r['files']['sweep.npz']
        with np.load(p/'sweep.npz') as a:actions.append(a['actions'].astype(float))
    a=np.stack(actions,axis=1);err=np.sqrt(((a[:,:,:8]-a[:,0:1,:8])**2).mean((2,3)));c=costs('normal')
    ix=oracle(err,c,len(err)*165);fixed=summary(err,c,np.full(len(err),BUDGETS.index(50)));optimal=summary(err,c,ix)
    result=dict(states=len(err),fixed50=fixed,oracle165=optimal,
        relative_rmse_reduction=1-optimal['mean_rmse8']/fixed['mean_rmse8'],
        retrospective=True,online_metric=False,new_test460_used=False,source_hashes=pins,
        objective='Minimum mean RMSE8 across all historical states with total calls<=165*N; exact integer DP; no online allocator supplied')
    dump(ROOT/'historical_oracle/RESULTS.json',result);save_npz(ROOT/'historical_oracle/CHOICES.npz',choices=ix)
    print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
