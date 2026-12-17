"""Equal-width random-feature ridge probes; no task IDs or held-out fitting."""
import numpy as np

GROUPS=('A','B','C','C_shuffled','oracle_cosine','oracle_strong')


def matrix(rows):
    return np.asarray([r['A']+r['B']+r['C']+r['oracle'] for r in rows],dtype=np.float64)


def indices(row,group):
    a=len(row['A']);b=a+len(row['B']);c=b+len(row['C'])
    if group=='A':return list(range(a))
    if group=='B':return list(range(b))
    if group in ('C','C_shuffled'):return list(range(c))
    if group=='oracle_cosine':return list(range(a))+[c]
    if group=='oracle_strong':return list(range(a))+list(range(c,c+4))
    raise ValueError(group)


def shuffled_world(x,rows,seed):
    x=x.copy();a=len(rows[0]['A'])+len(rows[0]['B']);b=a+len(rows[0]['C'])
    rng=np.random.default_rng(seed)
    groups={}
    for i,r in enumerate(rows):groups.setdefault((r['layer'],r['step'],r['age']),[]).append(i)
    for ids in groups.values():
        # A derangement via a nonzero cyclic shift preserves row-wise world features.
        shift=int(rng.integers(1,len(ids))) if len(ids)>1 else 0
        x[np.asarray(ids),a:b]=x[np.roll(ids,shift),a:b].copy()
    return x


def design(x,mean,scale,projection):
    z=np.clip((x-mean)/scale,-8,8)
    return np.column_stack((np.ones(len(z)),np.tanh(z@projection)))


def fit_one(x,y,ids,penalty,seed):
    x=x[:,ids];mean=x.mean(0);scale=x.std(0);scale[scale<1e-8]=1.
    w=np.random.default_rng(seed).normal(size=(x.shape[1],64))/np.sqrt(x.shape[1])
    z=design(x,mean,scale,w);yc=float(y.mean())
    reg=np.eye(z.shape[1])*penalty;reg[0,0]=0
    coef=np.linalg.solve(z.T@z/len(z)+reg,z.T@(y-yc)/len(z))
    return dict(ids=ids,mean=mean.tolist(),scale=scale.tolist(),projection=w.tolist(),
                coef=coef.tolist(),center=yc,penalty=penalty,seed=seed)


def predict(models,x):
    pred=[]
    for m in models:
        z=design(x[:,m['ids']],np.asarray(m['mean']),np.asarray(m['scale']),np.asarray(m['projection']))
        pred.append(z@np.asarray(m['coef'])+m['center'])
    return np.mean(pred,axis=0)


def rank(values):
    values=np.asarray(values);order=np.argsort(values,kind='stable');out=np.empty(len(values),float)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:j+=1
        out[order[i:j]]=(i+j-1)/2;i=j
    return out


def correlation(a,b):
    a,b=rank(a),rank(b)
    if a.std()==0 or b.std()==0:return None
    return float(np.corrcoef(a,b)[0,1])


def metrics(rows,pred):
    y=np.log(np.maximum([r['rmse'] for r in rows],1e-8))
    cells={};states={}
    for i,r in enumerate(rows):
        cells.setdefault((r['layer'],r['step'],r['age']),[]).append(i)
        states.setdefault(r['state_id'],[]).append(i)
    within=[correlation(pred[ids],y[ids]) for ids in cells.values()]
    selected=[];random=[]
    for ids in states.values():
        ordered=sorted(ids,key=lambda i:(pred[i],i));k=len(ids)//2
        selected.append(np.mean([rows[i]['rmse'] for i in ordered[:k]]))
        random.append(np.mean([rows[i]['rmse'] for i in ids]))
    return dict(log_mse=float(np.mean((pred-y)**2)),spearman=correlation(pred,y),
        within_site_spearman_mean=float(np.mean([v for v in within if v is not None])) if any(v is not None for v in within) else None,
        lowest_half_single_error=float(np.mean(selected)),all_single_error=float(np.mean(random)),
        rows=len(rows),states=len(states))


def fit(train,validation):
    assert {r['task'] for r in train}=={r['task'] for r in validation}
    x=matrix(train);vx=matrix(validation)
    y=np.log(np.maximum([r['rmse'] for r in train],1e-8))
    vy=np.log(np.maximum([r['rmse'] for r in validation],1e-8))
    bundle={};selection={}
    for group in GROUPS:
        tx=shuffled_world(x,train,411) if group=='C_shuffled' else x
        tv=shuffled_world(vx,validation,412) if group=='C_shuffled' else vx
        candidates=[]
        for penalty in (.001,.01,.1,1.):
            models=[fit_one(tx,y,indices(train[0],group),penalty,seed) for seed in (17,31,53)]
            mse=float(np.mean((predict(models,tv)-vy)**2))
            candidates.append((mse,penalty,models))
        _,penalty,models=min(candidates,key=lambda v:(v[0],v[1]))
        bundle[group]=models
        selection[group]=dict(penalty=penalty,validation=metrics(validation,predict(models,tv)))
    return bundle,selection


class Policy:
    def __init__(self,group,models,train):
        assert group in ('A','B','C')
        self.group,self.models=group,models
        self.dim=sum(len(train[0][k]) for k in ('A','B','C','oracle'))
        scores=predict(models,matrix(train))
        self.threshold={t:float(np.median([scores[i] for i,r in enumerate(train)
                         if r['step']==t and r['age']==1])) for t in (3,6,9)}

    def score(self,a,b,c):
        x=np.zeros((1,self.dim));v=a+b+c;x[0,:len(v)]=v
        # No oracle labels/features are ever available to the policy.
        assert all(max(m['ids'])<len(v) for m in self.models)
        return predict(self.models,x)[0]
