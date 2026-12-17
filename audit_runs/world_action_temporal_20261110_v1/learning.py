"""Episode-balanced training, independent confirmation and exact-cost diagnostics."""
import argparse
from collections import defaultdict
import numpy as np
from common import ROOT,protocol,read,write,sha,data_folder,read_episode

MODELS=('temporal','baseline','motion','world','residual')
RAW={'temporal':'temporal_raw','world':'world_raw','residual':'residual_raw'}
FEATURES=('input','prefix','motion','temporal_raw','world_raw','residual_raw')
WIDTHS=dict(input=14,prefix=19,motion=8,temporal_raw=2,world_raw=2,residual_raw=2)
ALPHAS=(.01,.1,1.,10.,100.)

def load_data(ids):
    rows=[];pins={}
    for task in protocol()['tasks']:
        for scene in ids:
            ep=read_episode(task,'teacher',scene);assert ep is not None,(task,scene)
            folder=data_folder(task,scene)
            receipt=read(folder/'COMPLETE.json');pins[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
            for index in range(ep['replans']):
                stem=f'{index:04d}';f=read(folder/f'{stem}.features.json');labels=read(folder/f'{stem}.labels.json')
                assert f['task']==task and f['scene_id']==scene and f['plan_index']==index
                assert labels['features_sha256']==sha(folder/f'{stem}.features.json')
                assert f['before_any_suffix_labels'] and f['history_valid']==(labels['errors_rmse8'] is not None)
                for name,width in WIDTHS.items():
                    assert len(f['features'][name])==width and np.isfinite(f['features'][name]).all()
                rows.append(dict(**f,errors=labels['errors_rmse8'] or [0.,0.],episode=f'{task}:{scene}'))
    return rows,pins

def weights(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[(r['task'],r['episode'])].append(i)
    tasks=sorted({t for t,e in groups});w=np.zeros(len(rows))
    for (task,episode),ix in groups.items():
        ne=sum(t==task for t,e in groups)
        w[ix]=1./(len(tasks)*ne*len(ix))
    assert np.isclose(w.sum(),1.)
    return w

def matrix(rows,kind,floor=1e-8):
    parts=[]
    if kind!='motion':
        parts += [np.asarray([r['features'][n] for r in rows],float) for n in ('input','prefix','motion')]
    else:parts=[np.asarray([r['features']['motion'] for r in rows],float)]
    if kind in RAW:
        raw=np.asarray([r['features'][RAW[kind]] for r in rows],float)
        parts.append((raw[:,0]/np.maximum(raw[:,1],floor))[:,None])
    x=np.concatenate(parts,axis=1);assert np.isfinite(x).all()
    return x

def fit_model(rows,kind,alpha):
    rows=[r for r in rows if r['history_valid']]
    assert rows and len({r['episode'] for r in rows})>=2
    floor=max(1e-8,.01*float(np.median([r['features'][RAW[kind]][1] for r in rows]))) if kind in RAW else 1e-8
    x=matrix(rows,kind,floor);w=weights(rows);mean=w@x
    scale=np.sqrt(w@((x-mean)**2));scale[scale<1e-12]=1.
    z=(x-mean)/scale;y=np.asarray([r['errors'][0]-r['errors'][1] for r in rows]);intercept=float(w@y)
    wn=w*len(rows)
    coef=np.linalg.solve(z.T@(wn[:,None]*z)+alpha*np.eye(z.shape[1]),z.T@(wn*(y-intercept)))
    return dict(kind=kind,alpha=alpha,floor=floor,mean=mean.tolist(),scale=scale.tolist(),
        coefficient=coef.tolist(),intercept=intercept,features=z.shape[1],training_episodes=sorted({r['episode'] for r in rows}))

def predict(model,rows):
    x=matrix(rows,model['kind'],model['floor'])
    return (x-np.asarray(model['mean']))/np.asarray(model['scale'])@np.asarray(model['coefficient'])+model['intercept']

def calibrate(scores,rows,target=138):
    scores=np.asarray(scores);valid=np.asarray([r['history_valid'] for r in rows])
    forced=int((~valid).sum());total_allowed=int(np.floor(len(rows)*(target-97)/68+1e-12))
    allowed=min(int(valid.sum()),max(0,total_allowed-forced))
    descending=np.sort(scores[valid])[::-1]
    threshold=max(0.,float(descending[allowed])) if allowed<len(descending) else 0.
    chosen=(scores>threshold)&valid
    return dict(threshold=threshold,valid_high_probability=float(chosen.sum()/valid.sum()) if valid.any() else 0.,
        actual_mean_calls=float(97+68*(chosen.sum()+forced)/len(rows)),target=target,
        forced_high=forced,calibration_rows=len(rows),unavoidable_overflow=forced>total_allowed)

def choose(scores,rows,calibration):
    return np.asarray([not r['history_valid'] or s>calibration['threshold'] for s,r in zip(scores,rows)],int)

def rank_choices(scores,rows):
    """Offline diagnostic only: equal per-episode counts, never an online policy."""
    result=np.ones(len(rows),int);groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['episode']].append(i)
    for ix in groups.values():
        valid=[i for i in ix if rows[i]['history_valid']];forced=len(ix)-len(valid)
        k=min(len(valid),max(0,int(np.floor(len(ix)*41/68+1e-12))-forced))
        result[valid]=0
        ranked=sorted(valid,key=lambda i:(-scores[i],i));result[ranked[:k]]=1
    return result

def episode_stats(rows,choices):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['episode']].append(i)
    output=[]
    for episode,ix in groups.items():
        valid=[i for i in ix if rows[i]['history_valid']]
        assert valid,'No usable temporal transitions in episode'
        errors=np.asarray([rows[i]['errors'] for i in valid]);c=np.asarray(choices)[valid]
        selected=float(errors[np.arange(len(valid)),c].mean())
        expected=float(errors[:,0].mean()-c.mean()*(errors[:,0]-errors[:,1]).mean())
        output.append(dict(task=rows[ix[0]]['task'],episode=episode,selected_rmse=selected,random_expected_rmse=expected,
            advantage=expected-selected,mean_calls=float(97+68*np.asarray(choices)[ix].mean()),high_count=int(c.sum())))
    return output

def macro(entries,field):
    tasks=sorted({r['task'] for r in entries})
    return float(np.mean([np.mean([r[field] for r in entries if r['task']==t]) for t in tasks]))

def select_alpha(rows,kind):
    tasks=sorted({r['task'] for r in rows});assert len(tasks)>=3
    losses={a:[] for a in ALPHAS};predictions={a:np.empty(len(rows)) for a in ALPHAS}
    for task in tasks:
        train=[r for r in rows if r['task']!=task];ix=[i for i,r in enumerate(rows) if r['task']==task]
        held=[rows[i] for i in ix];valid=np.array([r['history_valid'] for r in held])
        truth=np.array([r['errors'][0]-r['errors'][1] for r in held])[valid]
        for a in ALPHAS:
            model=fit_model(train,kind,a);p=predict(model,held);predictions[a][ix]=p
            losses[a].append(float(weights([r for r in held if r['history_valid']])@((p[valid]-truth)**2)))
    best=min(ALPHAS,key=lambda a:(np.mean(losses[a]),-a))
    return best,predictions[best],{str(a):float(np.mean(v)) for a,v in losses.items()}

def nested_oof(rows,kind):
    predictions=np.empty(len(rows));choices=np.empty(len(rows),int);folds=[]
    for task in sorted({r['task'] for r in rows}):
        train=[r for r in rows if r['task']!=task];ix=[i for i,r in enumerate(rows) if r['task']==task]
        alpha,inner,cv=select_alpha(train,kind);model=fit_model(train,kind,alpha)
        p=predict(model,[rows[i] for i in ix]);c=calibrate(inner,train)
        predictions[ix]=p;choices[ix]=choose(p,[rows[i] for i in ix],c)
        folds.append(dict(held_out_task=task,alpha=alpha,calibration=c,training_episodes=model['training_episodes']))
    return predictions,choices,folds

def fit_deployment():
    # No confirmation or pilot path is opened by the fitting stage.
    train,tp=load_data([0,1,2]);calibration,cp=load_data([3])
    out=ROOT/'deployment';out.mkdir(exist_ok=True)
    assert not (out/'COMPLETE.json').exists(),'Frozen deployment must not be refitted'
    models={};diagnostics={};oof={};causal={}
    for kind in MODELS:
        scores,choices,folds=nested_oof(train,kind);oof[kind]=scores;causal[kind]=choices
        alpha,_,cv=select_alpha(train,kind);model=fit_model(train,kind,alpha)
        c=calibrate(predict(model,calibration),calibration)
        models[kind]=dict(model=model,calibration=c)
        ranks=rank_choices(scores,train)
        diagnostics[kind]=dict(folds=folds,alpha_cv=cv,
            rank_matched=episode_stats(train,ranks),causal=episode_stats(train,choices))
    simple=min(protocol()['simple_candidates'],key=lambda k:(-macro(diagnostics[k]['rank_matched'],'advantage'),models[k]['model']['features'],k))
    temporal=rank_choices(oof['temporal'],train);other=rank_choices(oof[simple],train)
    advantage=macro(diagnostics['temporal']['rank_matched'],'advantage')
    increment=advantage-macro(diagnostics[simple]['rank_matched'],'advantage')
    valid=np.array([r['history_valid'] for r in train])
    rank_agreement=float(np.mean(temporal[valid]==other[valid]));causal_agreement=float(np.mean(causal['temporal'][valid]==causal[simple][valid]))
    causal_advantage=macro(diagnostics['temporal']['causal'],'advantage')
    ready=advantage>0 and increment>0 and causal_advantage>0 and max(rank_agreement,causal_agreement)<.99
    fit=dict(models=models,simple_kind=simple,low=97,high=165,target=138,manifest_sha256=sha(ROOT/'MANIFEST.json'),
        train_calibration_receipts={**tp,**cp},confirmation_read=False,rank_diagnostic='Offline same-count ranking only; deployment uses frozen causal thresholds')
    write(out/'FIT.json',fit)
    write(out/'TRAIN_REPORT.json',dict(diagnostics=diagnostics,selected_simple=simple,primary_advantage=advantage,
        primary_increment=increment,rank_agreement=rank_agreement,causal_agreement=causal_agreement,causal_advantage=causal_advantage,
        ready_for_confirmation=ready,confirmation_read=False))
    write(out/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),fit_sha256=sha(out/'FIT.json'),
        train_report_sha256=sha(out/'TRAIN_REPORT.json'),ready_for_confirmation=ready))
    print('FIT_FROZEN',simple,'ready_for_confirmation',ready,flush=True)

def bootstrap_effects(entries,repeats=1000):
    tasks=sorted({e['task'] for e in entries});rng=np.random.default_rng(20261110);samples=[]
    for _ in range(repeats):
        values=[]
        for task in rng.choice(tasks,len(tasks),replace=True):
            group=[e for e in entries if e['task']==task]
            selected=rng.integers(len(group),size=len(group))
            values.append(np.mean([[group[i]['advantage'],group[i]['increment']] for i in selected],axis=0))
        samples.append(np.mean(values,axis=0))
    return np.quantile(samples,[.025,.975],axis=0).tolist()

def gate_decision(advantage,increment,interval,agreement,extra):
    if advantage<=0 or increment<=0 or agreement>=.99:return 'stop'
    if interval[0][0]>0 and interval[0][1]>0:return 'pass'
    return 'stop_unconfirmed' if extra else 'extra_confirmation'

def confirm(extra=False):
    from common import bundle
    fit=bundle();ids=[4,5,11,12] if extra else [4,5]
    rows,pins=load_data(ids);scores={k:predict(v['model'],rows) for k,v in fit['models'].items()}
    ranks={k:rank_choices(v,rows) for k,v in scores.items()}
    stats={k:episode_stats(rows,c) for k,c in ranks.items()};simple=fit['simple_kind']
    left={e['episode']:e for e in stats['temporal']};right={e['episode']:e for e in stats[simple]}
    entries=[dict(**e,increment=e['advantage']-right[key]['advantage']) for key,e in left.items()]
    advantage=macro(entries,'advantage');increment=macro(entries,'increment')
    interval=bootstrap_effects(entries,protocol()['bootstrap_repeats'])
    valid=np.array([r['history_valid'] for r in rows]);agreement=float(np.mean(ranks['temporal'][valid]==ranks[simple][valid]))
    choices={k:choose(scores[k],rows,v['calibration']) for k,v in fit['models'].items()}
    causal={k:episode_stats(rows,c) for k,c in choices.items()}
    causal_agreement=float(np.mean(choices['temporal'][valid]==choices[simple][valid]))
    causal_advantage=macro(causal['temporal'],'advantage')
    decision=gate_decision(advantage,increment,interval,max(agreement,causal_agreement),extra)
    if causal_advantage<=0:decision='stop'
    value=dict(decision=decision,extra_round=extra,fit_sha256=sha(ROOT/'deployment/FIT.json'),
        primary_advantage=advantage,increment_over_simple=increment,interval95=interval,rank_agreement=agreement,
        causal_agreement=causal_agreement,causal_advantage=causal_advantage,
        rank_matched=stats,causal_threshold_results=causal,source_receipts=pins,
        interpretation='Rank-matched analysis uses complete episode scores offline and is not an online policy; causal frozen-threshold costs are reported separately.')
    write(ROOT/'analysis'/('CONFIRM_EXTRA.json' if extra else 'CONFIRM.json'),value)
    write(ROOT/'analysis/DECISION.json',value)
    print('CONFIRMATION',decision,advantage,increment,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','confirm','extra']);args=p.parse_args()
    if args.stage=='fit':fit_deployment()
    else:confirm(args.stage=='extra')
