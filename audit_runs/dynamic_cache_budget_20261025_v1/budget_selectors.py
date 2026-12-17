"""Small CPU predictors; fit APIs receive training/validation only."""
import numpy as np


def isotonic_fit(x, y):
    """Nondecreasing weighted PAVA on unique scalar features, log-error targets."""
    order = np.argsort(x,kind='stable')
    xs,ys = np.asarray(x)[order],np.asarray(y)[order]
    unique,starts,counts = np.unique(xs,return_index=True,return_counts=True)
    means = np.add.reduceat(ys,starts)/counts
    blocks = []
    for i,(mean,count) in enumerate(zip(means,counts)):
        blocks.append([i,i,float(mean*count),int(count)])
        while len(blocks)>1 and blocks[-2][2]/blocks[-2][3] > blocks[-1][2]/blocks[-1][3]:
            b=blocks.pop();a=blocks.pop()
            blocks.append([a[0],b[1],a[2]+b[2],a[3]+b[3]])
    fitted = np.empty(len(unique))
    for a,b,total,count in blocks:
        fitted[a:b+1] = total/count
    return dict(x=unique.tolist(),y=fitted.tolist())


def isotonic_predict(model,x):
    return np.interp(x,model['x'],model['y'])


def ridge_fit(x,y,alpha):
    mean=x.mean(0)
    scale=x.std(0)
    scale=np.where(scale>1e-8,scale,1.)
    z=(x-mean)/scale
    center=y.mean(0)
    coef=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-center))
    return dict(mean=mean.tolist(),scale=scale.tolist(),center=center.tolist(),coef=coef.tolist(),alpha=alpha)


def ridge_predict(model,x):
    return ((x-model['mean'])/model['scale'])@np.asarray(model['coef'])+model['center']


def choose(predicted_errors,costs,tolerance):
    """No actual error/Full output allowed here. Full is always eligible."""
    allowed=predicted_errors<=tolerance
    allowed[:,0]=True
    return np.argmin(np.where(allowed,np.broadcast_to(costs,allowed.shape),np.inf),axis=1)


def fit_routes(features,errors,train,val,alphas):
    names=sorted(features[0])
    x=np.asarray([[f[n] for n in names] for f in features],dtype=np.float64)
    assert np.isfinite(x).all() and np.isfinite(errors).all()
    y=np.log(np.maximum(errors[:,1:],1e-8))
    models={}
    for route,candidates in [('probe',['probe_score']),('observation',['obs_score','world_score'])]:
        trials=[]
        for name in candidates:
            col=names.index(name)
            for direction in (1,-1):
                fits=[isotonic_fit(direction*x[train,col],y[train,j]) for j in range(y.shape[1])]
                vp=np.column_stack([isotonic_predict(f,direction*x[val,col]) for f in fits])
                trials.append((float(np.mean((vp-y[val])**2)),name,direction,fits))
        loss,name,direction,fits=min(trials,key=lambda a:(a[0],a[1],a[2]))
        models[route]=dict(kind='isotonic',feature=name,direction=direction,fits=fits,validation_log_mse=loss)
    for route,prefixes in [('predictor',['probe','obs','world']),('predictor_probe_only',['probe']),
                           ('predictor_observation_only',['obs','world'])]:
        cols=[i for i,n in enumerate(names) if any(n.startswith(p) for p in prefixes)]
        trials=[]
        for alpha in alphas:
            fit=ridge_fit(x[train][:,cols],y[train],alpha)
            vp=ridge_predict(fit,x[val][:,cols])
            trials.append((float(np.mean((vp-y[val])**2)),alpha,fit))
        loss,alpha,fit=min(trials,key=lambda a:(a[0],a[1]))
        models[route]=dict(kind='ridge',features=[names[i] for i in cols],fit=fit,validation_log_mse=loss)
    for model in models.values():
        vp=predict_log(model,features,val)
        model['log_margin']=np.maximum(0,np.quantile(y[val]-vp,.9,axis=0)).tolist()
    return models


def predict_log(model,features,indices):
    if model['kind']=='isotonic':
        x=np.array([features[i][model['feature']]*model['direction'] for i in indices])
        return np.column_stack([isotonic_predict(f,x) for f in model['fits']])
    x=np.array([[features[i][n] for n in model['features']] for i in indices])
    return ridge_predict(model['fit'],x)


def predict(model,features,indices):
    pred=np.exp(np.clip(predict_log(model,features,indices)+model['log_margin'],-30,20))
    return np.column_stack([np.zeros(len(indices)),pred])
