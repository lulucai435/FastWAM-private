"""Token-preserving representation training; preprocessing is fitted on train only."""
import numpy as np
import torch
from experiment import *
from vendor.bsf import VanillaBSF,DeadTracker

def load_arrays(group):
    rows=records(group);values={}
    for s in rows:
        p=state_dir(group,s['id']);assert checked(p)
        assert read(p/'COMPLETE.json')['input_sha256']==s['observation_sha256']
        with np.load(p/'arrays.npz') as a:
            for k in a.files:values.setdefault(k,[]).append(a[k])
    return rows,{k:np.stack(v) for k,v in values.items()}

def site_tokens(arrays,site):
    return arrays['targets'][:,0] if site==SITES[-1] else arrays['prefix'][:,SITES.index(site)]

class Representation:
    def __init__(self,payload,device='cpu'):
        self.payload=payload;self.kind=payload['kind'];self.device=device
        self.mean=payload['mean'].to(device);self.scale=payload['scale'].to(device)
        if self.kind=='pca':self.basis=payload['basis'].to(device)
        else:
            c=payload['config'];self.model=VanillaBSF(**c).to(device)
            self.model.load_state_dict(payload['state']);self.model.eval()
    def normalize(self,x):return (x.float()-self.mean)/self.scale
    @torch.no_grad()
    def codes(self,x):
        z=self.normalize(x);shape=z.shape[:-1]
        if self.kind=='pca':return z@self.basis
        return self.model.encode(z.reshape(-1,z.shape[-1])).reshape(*shape,-1)
    @torch.no_grad()
    def reconstruction(self,x):
        z=self.codes(x)
        if self.kind=='pca':xhat=z@self.basis.T
        else:xhat=z@self.model.W_dec
        return xhat*self.scale+self.mean
    @torch.no_grad()
    def pooled(self,x):
        z=self.codes(x)
        return torch.cat([z.mean(-2),z.std(-2,unbiased=False)],dim=-1)
    @torch.no_grad()
    def selected_delta(self,current,reference,groups):
        assert self.kind!='pca'
        z=self.codes(reference)-self.codes(current);b=self.model.group_size
        cols=torch.tensor([g*b+j for g in groups for j in range(b)],device=z.device)
        return (z.index_select(-1,cols)@self.model.W_dec.index_select(0,cols))*self.scale

def rep_path(site,kind):return ROOT/'fit/models'/f'{site}_{kind}'
def load_rep(site,kind,device='cpu'):
    p=rep_path(site,kind);assert checked(p)
    frozen=ROOT/'fit/SELECTION.json'
    if frozen.exists():assert read(frozen)['representations'][str(p/'COMPLETE.json')]==sha(p/'COMPLETE.json')
    payload=torch.load(p/'weights.pt',map_location='cpu',weights_only=True)
    return Representation(payload,device)

def fit_representation(site,kind,train,validation):
    out=rep_path(site,kind)
    if checked(out):return load_rep(site,kind,'cuda')
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(20261027)
    x=torch.as_tensor(train,dtype=torch.float32,device='cuda')
    mean=x.mean(0);scale=((x-mean).square().mean()).sqrt().clamp_min(1e-8)
    z=((x-mean)/scale).reshape(-1,x.shape[-1]);d=z.shape[-1]
    payload=dict(kind=kind,mean=mean.cpu(),scale=scale.cpu())
    if kind=='pca':
        _,_,v=torch.pca_lowrank(z,q=min(96,*z.shape),center=False,niter=2)
        payload['basis']=v.cpu()
    else:
        b=3 if kind=='bsf' else 1
        config=dict(d=d,n_groups=96//b,group_size=b,k=12//b)
        model=VanillaBSF(**config).cuda();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        tracker=DeadTracker(config['n_groups'],window=250,device='cuda')
        losses=[]
        for step in range(1000):
            ix=torch.randint(len(z),(min(512,len(z)),),device='cuda');clean=z[ix]
            noisy=clean+torch.randn_like(clean)*(.1*clean.norm(dim=-1,keepdim=True)/(d**.5))
            loss,info=model.loss(noisy,clean,tracker.dead_mask)
            assert torch.isfinite(loss),'Nonfinite featurizer loss'
            optimizer.zero_grad();loss.backward();optimizer.step();tracker.update(info['fired'])
            if step%100==0:
                losses.append(dict(step=step,loss=float(loss)))
                progress=dict(stage='fit',site=site,family=kind,step=step,loss=float(loss))
                dump(ROOT/'jobs/pilot/PROGRESS.json',progress);print('FIT_PROGRESS',progress,flush=True)
        payload.update(config=config,state={k:v.detach().cpu() for k,v in model.state_dict().items()},losses=losses)
    rep=Representation(payload,'cuda')
    v=torch.as_tensor(validation,dtype=torch.float32,device='cuda')
    with torch.no_grad():
        stats={}
        for name,t in [('train',x),('validation',v)]:
            denom=(t-rep.mean).square().mean().clamp_min(1e-12)
            err=(t-rep.reconstruction(t)).square().mean()
            code=rep.codes(t)
            stats[name]=dict(reconstruction_relative_mse=float(err/denom),
                active_coordinates=float((code!=0).float().sum(-1).mean()),states=len(t))
    torch.save(payload,out/'weights.pt.tmp');(out/'weights.pt.tmp').replace(out/'weights.pt')
    dump(out/'METRICS.json',stats);seal(out,['weights.pt','METRICS.json'],site=site,kind=kind)
    return rep

def ridge_fit(x,y,alpha):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    mean=x.mean(0);scale=x.std(0);scale=np.where(scale>1e-8,scale,1.)
    z=(x-mean)/scale;center=y.mean(0)
    if z.shape[1]>len(z):coef=z.T@np.linalg.solve(z@z.T+alpha*np.eye(len(z)),y-center)
    else:coef=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-center))
    return dict(mean=mean.tolist(),scale=scale.tolist(),center=center.tolist(),coef=coef.tolist(),alpha=alpha)
def ridge_predict(model,x):return ((np.asarray(x)-model['mean'])/model['scale'])@np.asarray(model['coef'])+model['center']
def r2(y,pred):
    den=np.sum((y-y.mean(0))**2,axis=0);valid=den>1e-10
    scores=1-np.sum((y-pred)**2,axis=0)/np.maximum(den,1e-10)
    return float(scores[valid].mean()) if valid.any() else 0.
def select_ridge(x,y,train,val):
    candidates=[]
    for a in (.1,1.,10.,100.):
        m=ridge_fit(x[train],y[train],a)
        loss=float(np.mean((ridge_predict(m,x[val])-y[val])**2))
        candidates.append((loss,a,m))
    loss,a,m=min(candidates,key=lambda c:(c[0],c[1]));return m,loss

def feature_families(arrays,device='cuda'):
    result={'probe19':arrays['probe19'].astype(np.float64)}
    for kind in ('pca','sae','bsf'):
        parts=[result['probe19']]
        for site in SITES[:3]:
            rep=load_rep(site,kind,device)
            token=torch.as_tensor(site_tokens(arrays,site),dtype=torch.float32,device=device)
            parts.append(rep.pooled(token).cpu().numpy())
        result[kind]=np.concatenate(parts,axis=1)
    return result

def errors(actions):return np.sqrt(np.mean((actions[:,1:,:8]-actions[:,0:1,:8])**2,axis=(2,3)))
def risk_predictions(model,x):return np.column_stack([np.zeros(len(x)),np.exp(np.clip(ridge_predict(model,x),-30,10))])
def allocation(pred,penalty):
    costs=np.array([300,232,165,97],dtype=float)/300
    return (pred**2+penalty*costs).argmin(1)
def calibrate_penalty(pred,target=165):
    costs=np.array([300,232,165,97]);candidates=[]
    for penalty in np.r_[0.,np.logspace(-10,-1,181)]:
        ix=allocation(pred,float(penalty));avg=float(costs[ix].mean())
        candidates.append((abs(avg-target),float(penalty),avg))
    _,penalty,avg=min(candidates);return dict(penalty=penalty,validation_mean_layer_calls=avg,target_layer_calls=target)
