"""Post-screen training-only diagnostics. No confirmation access or deployment change."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import learning as L

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def rho(x,y):
    def rank(a):
        order=np.argsort(a,kind='stable');r=np.empty(len(a),float);start=0
        while start<len(a):
            end=start+1
            while end<len(a) and a[order[end]]==a[order[start]]:end+=1
            r[order[start:end]]=(start+end-1)/2.;start=end
        return r
    if len(x)<3 or np.std(x)==0 or np.std(y)==0:return None
    return float(np.corrcoef(rank(np.asarray(x)),rank(np.asarray(y)))[0,1])

def main():
    rows=[];sources={}
    for task in read(ROOT/'PROTOCOL.json')['tasks']:
        for scene in (0,1,2):
            folder=ROOT/'data'/task/f'{scene:04d}';receipt=read(folder/'COMPLETE.json');sources[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json')
            for i in range(receipt['plans']):
                fp=folder/f'{i:04d}.features.json';lp=folder/f'{i:04d}.labels.json';f=read(fp);lab=read(lp)
                assert sha(fp)==receipt['files'][fp.name]==lab['features_sha256'] and sha(lp)==receipt['files'][lp.name]
                assert f['task']==task and f['scene_id']==scene
                rows.append(dict(**f,episode=f'{task}:{scene}',errors=lab['errors_rmse8'] or [0.,0.]))
    valid=np.array([r['history_valid'] for r in rows]);truth=np.array([r['errors'][0]-r['errors'][1] for r in rows]);errors=np.array([r['errors'] for r in rows])
    tasks=sorted({r['task'] for r in rows});episodes=sorted({r['episode'] for r in rows})
    def allocation(scores):
        stats=L.episode_stats(rows,L.rank_choices(scores,rows))
        return dict(advantage=L.macro(stats,'advantage'),selected_rmse=L.macro(stats,'selected_rmse'),
            per_task={t:float(np.mean([e['advantage'] for e in stats if e['task']==t])) for t in tasks},episodes=stats)
    raw={k:np.array([r['features'][k+'_raw'][0]/max(1e-8,r['features'][k+'_raw'][1]) for r in rows]) for k in ('temporal','world','residual')}
    raw['motion']=np.array([r['features']['motion'][0] for r in rows]);raw['plan_index']=np.array([r['plan_index'] for r in rows],float)
    raw_results={}
    for name,scores in raw.items():
        correlations=[]
        for e in episodes:
            ix=np.array([r['episode']==e and r['history_valid'] for r in rows]);rr=rho(scores[ix],truth[ix])
            correlations.append(dict(task=e.split(':')[0],episode=e,spearman_gain=rr,spearman_low_error=rho(scores[ix],errors[ix,0])))
        raw_results[name]=dict(high_score_gets_high_budget=allocation(scores),low_score_gets_high_budget=allocation(-scores),
            episode_correlations=correlations,macro_gain_rho=L.macro(correlations,'spearman_gain'),
            macro_low_error_rho=L.macro(correlations,'spearman_low_error'))
    cv={}
    for kind in ('baseline','temporal','motion'):
        cv[kind]={}
        for split in ('held_out_task','held_out_scene_index'):
            scores=np.empty(len(rows));folds=[]
            for group in (tasks if split=='held_out_task' else (0,1,2)):
                held=np.array([(r['task']==group if split=='held_out_task' else r['scene_id']==group) for r in rows]);train=[r for r,h in zip(rows,held) if not h]
                model=L.fit_model(train,kind,100.);p=L.predict(model,[r for r,h in zip(rows,held) if h]);scores[held]=p
                folds.append(dict(held_out=str(group),training_episodes=model['training_episodes']))
            cv[kind][split]=dict(**allocation(scores),folds=folds,alpha=100.)
    report=read(ROOT/'deployment/TRAIN_REPORT.json');left=report['diagnostics']['temporal']['rank_matched'];right={e['episode']:e for e in report['diagnostics']['baseline']['rank_matched']}
    effects=[dict(**e,increment=e['advantage']-right[e['episode']]['advantage']) for e in left]
    intervals=L.bootstrap_effects(effects,10000)
    oracle=[]
    for t in tasks:
        ix=np.array([r['task']==t and r['history_valid'] for r in rows]);g=truth[ix]
        oracle.append(dict(task=t,valid_plans=int(ix.sum()),gain_mean=float(g.mean()),gain_std=float(g.std()),negative_gain_fraction=float(np.mean(g<0))))
    out=dict(scope='Post-hoc diagnostics on original training scenes0/1/2 only; original failed gate and frozen deployment unchanged',
        confirmation_accessed=False,rows=len(rows),valid_rows=int(valid.sum()),raw_signals=raw_results,fixed_alpha_CV=cv,
        original_temporal_advantage_and_increment95=intervals,original_bootstrap_repeats=10000,gain_distribution=oracle,
        caveats=['Raw score reversal and split comparisons are exploratory, not validated deployment candidates.',
                 'Held-out-scene diagnostic trains on other episodes of every task; it does not measure unseen-task transfer.',
                 'RMSE labels are differences from full300 outputs; no causal SR label is available in this teacher dataset.'],
        source_receipts=sources,manifest_sha256=sha(ROOT/'MANIFEST.json'),script_sha256=sha(Path(__file__)))
    p=ROOT/'analysis/FAILURE_DIAGNOSTIC.json';temp=p.with_suffix('.tmp');temp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');temp.replace(p)
    print('RAW_SIGNALS',{k:dict(rho_gain=v['macro_gain_rho'],rho_low_error=v['macro_low_error_rho'],forward_adv=v['high_score_gets_high_budget']['advantage'],reverse_adv=v['low_score_gets_high_budget']['advantage']) for k,v in raw_results.items()})
    print('CROSS_VALIDATION',{k:{s:dict(advantage=v['advantage'],per_task=v['per_task']) for s,v in modes.items()} for k,modes in cv.items()})
    print('ORIGINAL_TEMPORAL_ADVANTAGE_INCREMENT_95',intervals)
    print('GAINS',oracle)

if __name__=='__main__':main()
