"""Independent CPU post-collection verification; never changes worker outputs.

Does not import the worker analysis or distance implementations. Full mode reads
every archived KV bundle. This script cannot substitute for actual GPU extraction.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
FROZEN=HERE/'frozen_v2'
SEEDS=(71,72,73,74)
INPUT_SHA='f03ba5091ab305f18ab080a4aaf7aec7d64d828839039708c0d8dcd41720ad96'
HARNESS_SHA='cd3b91a9e44b94c41fb442f6ec57ffe6fa7248c49684d11f4e43f7deae7d137a'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def close(a,b):
    if a is None or b is None:
        assert a is b,(a,b)
    else:
        assert math.isclose(float(a),float(b),rel_tol=2e-10,abs_tol=2e-12),(a,b)


def ranks(values):
    values=np.asarray(values)
    order=np.argsort(values,kind='stable');out=np.empty(len(values),dtype=np.float64)
    lo=0
    while lo<len(values):
        hi=lo+1
        while hi<len(values) and values[order[hi]]==values[order[lo]]:hi+=1
        out[order[lo:hi]]=(lo+1+hi)/2
        lo=hi
    return out


def correlation(a,b):
    if len(a)<3 or len(set(a))<2 or len(set(b))<2:return None
    x,y=ranks(a),ranks(b)
    x-=math.fsum(x)/len(x);y-=math.fsum(y)/len(y)
    return math.fsum(x*y)/math.sqrt(math.fsum(x*x)*math.fsum(y*y))


def centered(values,tasks):
    out=np.asarray(values,dtype=np.float64).copy()
    for t in set(tasks):
        indices=[i for i,g in enumerate(tasks) if g==t]
        # Match the declared raw-space centering before ranking; changing the
        # reduction order can change exact residual ties through cancellation.
        out[indices]-=np.mean(out[indices])
    return out


def classification(score,labels):
    score=np.asarray(score);labels=np.asarray(labels,dtype=bool)
    p,n=score[labels],score[~labels]
    if not len(p) or not len(n):return None,None
    auc=float(np.mean((p[:,None]>n)+.5*(p[:,None]==n)))
    ap=math.fsum(float(np.sum((score==v)&labels))/len(p)*float(labels[score>=v].mean())
                 for v in np.unique(score))
    return auc,ap


def metrics(signal,k4,full,tasks):
    signal=np.asarray(signal);k4=np.asarray(k4);full=np.asarray(full)
    reliable=k4<.1
    ra,rp=classification(-signal,reliable);sa,sp=classification(signal,~reliable)
    return dict(n=len(signal),reliable=int(reliable.sum()),stale=int((~reliable).sum()),
        reliable_fraction=float(reliable.mean()),rho_k4=correlation(signal,k4),
        rho_full16=correlation(signal,full),
        task_demeaned_rho_k4=correlation(centered(signal,tasks),centered(k4,tasks)),
        task_demeaned_rho_full16=correlation(centered(signal,tasks),centered(full,tasks)),
        reliable_auroc=ra,reliable_ap=rp,stale_auroc=sa,stale_ap=sp)


def distance(a,b):
    """Layer/K-or-V loops and dot products, independent of worker reductions."""
    if a.shape!=b.shape or a.ndim!=4 or a.shape[1]!=2:raise ValueError('KV shape mismatch')
    out=np.empty((*a.shape[:2],3),dtype=np.float64)
    for layer,kind in itertools.product(range(a.shape[0]),range(2)):
        x=np.asarray(a[layer,kind],dtype=np.float64).ravel()
        y=np.asarray(b[layer,kind],dtype=np.float64).ravel()
        if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite KV')
        nx,ny=math.sqrt(float(x@x)),math.sqrt(float(y@y))
        if nx==0 or ny==0:raise ValueError('Undefined zero-norm cosine')
        delta=x-y;norm=math.sqrt(float(delta@delta))
        out[layer,kind]=norm,norm/max(ny,1e-12),1-min(1,max(-1,float(x@y)/(nx*ny)))
    return out


def check_statistics(summary,scores,catalog):
    tr=catalog['transitions']
    k4=np.array([r['k4_rmse'] for r in tr]);full=np.array([r['full16_rmse'] for r in tr])
    tasks=np.array([f"{r['key'][0]}/task{r['key'][1]}" for r in tr])
    table={(r['candidate'],r['seed']):r for r in summary['table']}
    per={(r['candidate'],r['seed'],r['task']):r for r in summary['per_task']}
    stable={r['candidate']:r for r in summary['stability']}
    assert len(table)==len(summary['table'])==900
    assert len(per)==len(summary['per_task'])==900*len(set(tasks))
    assert len(stable)==len(summary['stability'])==180
    for layer,kind,metric in itertools.product(range(30),range(2),range(3)):
        name=f"l{layer:02d}/{('K','V')[kind]}/{('l2','relative_l2','cosine_distance')[metric]}"
        values=scores[:,:,layer,kind,metric]
        for seed,x in [*zip(SEEDS,values.T),('mean4',values.mean(axis=1))]:
            row=table[(name,seed)]
            expected=metrics(x,k4,full,tasks)
            for field,v in expected.items():close(v,row[field])
            assert row['classification_undefined_reason']==('single_class' if expected['reliable_auroc'] is None else None)
            assert row['rho_undefined_reason']==('fewer_than_3_or_constant' if expected['rho_k4'] is None else None)
            signs=dict(positive=0,negative=0,zero=0,undefined=0)
            for task in set(tasks):
                mask=tasks==task
                sub=metrics(x[mask],k4[mask],full[mask],tasks[mask])
                for field,v in sub.items():close(v,per[(name,seed,task)][field])
                r=sub['rho_k4'];sign='undefined' if r is None else 'positive' if r>0 else 'negative' if r<0 else 'zero'
                signs[sign]+=1
            for sign,n in signs.items():assert row['tasks_'+sign]==n
        s=stable[name]
        mean=values.mean(axis=1)
        sd=np.sqrt(np.sum((values-mean[:,None])**2,axis=1)/3)
        relative=sd/np.maximum(abs(mean),1e-12)
        for field,v in dict(score_std_mean=sd.mean(),score_std_median=np.median(sd),
            score_std_p95=np.quantile(sd,.95),relative_std_median=np.median(relative),
            relative_std_p95=np.quantile(relative,.95)).items():close(v,s[field])
        assert len(s['pairwise_seed_rho'])==6 and len(s['disjoint_pair_mean_rho'])==3 and len(s['seed_vs_other_three_rho'])==4
        for item,(i,j) in zip(s['pairwise_seed_rho'],itertools.combinations(range(4),2)):
            assert item['seeds']==[SEEDS[i],SEEDS[j]]
            close(correlation(values[:,i],values[:,j]),item['rho'])
        halves=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]
        for item,(a,b) in zip(s['disjoint_pair_mean_rho'],halves):
            assert item['first']==[SEEDS[i] for i in a] and item['second']==[SEEDS[i] for i in b]
            close(correlation(values[:,a].mean(axis=1),values[:,b].mean(axis=1)),item['rho'])
        for i,item in enumerate(s['seed_vs_other_three_rho']):
            assert item['seed']==SEEDS[i]
            close(correlation(values[:,i],np.delete(values,i,axis=1).mean(axis=1)),item['rho'])
        for field in ('rho_k4','task_demeaned_rho_k4','reliable_auroc','reliable_ap'):
            v=[table[(name,seed)][field] for seed in SEEDS if table[(name,seed)][field] is not None]
            reported=s[field+'_seed_range']
            if v:
                assert len(reported)==2
                close(min(v),reported[0]);close(max(v),reported[1])
            else:assert reported is None
    ranked=sorted((r for r in table.values() if r['seed']=='mean4' and r['task_demeaned_rho_k4'] is not None),
        key=lambda r:(-r['task_demeaned_rho_k4'],-(r['reliable_auroc'] if r['reliable_auroc'] is not None else -1),r['candidate']))
    assert summary['best']==(ranked[0] if ranked else None)
    assert summary['transitions']==len(tr) and summary['reliable']==int((k4<.1).sum()) and summary['stale']==int((k4>=.1).sum())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,default=Path('/data/ckpt/FastWAM/audits/20260925_future_kv_reliability_v1'))
    args=parser.parse_args();raw=args.raw
    # Fail before any output if the real completed extraction is absent.
    marker=read(raw/'ANALYSIS_COMPLETE.json');complete=read(raw/'EXTRACTION_COMPLETE.json')
    torch.set_num_threads(2)
    frozen=read(FROZEN/'MANIFEST.json')
    assert hashlib.sha256(json.dumps(frozen['files'],sort_keys=True).encode()).hexdigest()==HARNESS_SHA
    for f in frozen['files']:assert sha(FROZEN/f['path'])==f['sha256']
    assert sha(FROZEN/'INPUTS.json')==INPUT_SHA
    catalog=read(FROZEN/'INPUTS.json');runtime=read(raw/'runtime.json')
    source=Path(catalog['production_source']);source_manifest=read(source/'SOURCE_MANIFEST.json')
    assert hashlib.sha256(json.dumps(source_manifest['files'],sort_keys=True).encode()).hexdigest()==catalog['production_source_sha256']
    for f in source_manifest['files']:assert sha(source/f['path'])==f['sha256']
    assert sha(raw/'runtime.json')==complete['runtime_sha256']
    assert runtime['inputs_sha256']==INPUT_SHA and runtime['harness_sha256']==sha(FROZEN/'MANIFEST.json')
    assert runtime['environment_steps']==0 and runtime['compiled'] is True and runtime['emulate_precision_casts'] is False
    assert 'H100' in runtime['gpu'] and runtime['dtype']=='bfloat16' and runtime['warmup_calls']==3
    assert marker['states']==408 and marker['transitions']==372 and marker['bundles']==1860
    assert marker['measured_joint_prefills']==1524 and marker['measured_action_nfe']==15240
    assert set(marker['artifacts'])=={'scores.npz','SUMMARY.json','metrics.csv','per_task.csv','RESULTS.md'}
    for name,digest in marker['artifacts'].items():
        assert Path(name).name==name and sha(raw/name)==digest
    with np.load(raw/'scores.npz',allow_pickle=False) as f:
        scores=f['scores'].copy()
        assert f['transition_keys'].tolist()==[str(t['key']) for t in catalog['transitions']]
    assert scores.shape==(372,4,30,2,3) and np.isfinite(scores).all()
    records={};bundles=set();call_count=0
    noise_hashes={}
    for seed in SEEDS:
        noise=torch.randn((1,48,2,14,28),generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).contiguous()
        noise_hashes[seed]=hashlib.sha256(str((str(noise.dtype),list(noise.shape))).encode()+noise.view(torch.uint8).numpy().tobytes()).hexdigest()
    for entry in complete['states']:
        assert Path(entry['file']).name==entry['file'] and sha(raw/entry['file'])==entry['sha256']
        row=read(raw/entry['file']);state=catalog['states'][row['id']]
        assert row['id'] not in records and row['key']==state['key'] and row['source_sha256']==state['sha256']
        seeds=list(SEEDS) if state['has_next'] else [71]
        assert [c['seed'] for c in row['calls']]==seeds
        call_count+=len(seeds)
        for call in row['calls']:
            p=call['trace']['prefill'];actions=call['trace']['action']
            assert p==[dict(tokens=294,current_tokens=98,current_cannot_see_future=True,future_can_see_all=True)]
            assert len(actions)==10 and all(a['mask_shape']==[32,130] and a['key_shapes']==[[1,98,3072]]*30
                and a['value_shapes']==[[1,98,3072]]*30 for a in actions)
            assert call['compile_graphs_delta']==0
            assert call['noise_sha256']==noise_hashes[call['seed']]
            assert all(call[k] is True for k in ('global_cpu_rng_unchanged','global_cuda_rng_unchanged',
                'current_kv_equal_seed71','action_equal_seed71','latent_equal_original'))
        assert (row['current'] is not None)==state['has_previous']
        assert [f['seed'] for f in row['future']]==(seeds if state['has_next'] else [])
        for item in row['future']+([row['current']] if row['current'] else []):
            assert Path(item['file']).name==item['file'] and item['file'] not in bundles
            assert item['identity']==state['key']
            bundles.add(item['file'])
        records[row['id']]=row
    assert set(records)==set(range(408)) and len(bundles)==1860 and call_count==1524

    def tensor(item,kind,seed):
        p=raw/'kv'/item['file'];assert sha(p)==item['sha256']
        x=torch.load(p,map_location='cpu',weights_only=True)
        assert x['identity']==item['identity'] and x['kind']==item['kind']==kind and x['seed']==item['seed']==seed
        assert x['kv'].shape==(30,2,98,3072) and x['kv'].dtype==torch.bfloat16
        return x['kv'].float().numpy()

    for i,t in enumerate(catalog['transitions']):
        p,c=[catalog['states'][t[k]] for k in ('previous_state','current_state')]
        assert p['key'][:3]==c['key'][:3] and p['key'][3]+1==c['key'][3] and c['key']==t['key']
        assert c['env_step']-p['env_step']==16
        assert sha(p['file'])==p['sha256'] and sha(c['file'])==c['sha256']
        with np.load(p['file'],allow_pickle=False) as old,np.load(c['file'],allow_pickle=False) as new:
            delta=old['normalized_action'][16:32]-new['normalized_action'][:16]
            assert float(np.sqrt(np.mean(delta[:4]**2)))==t['k4_rmse']
            assert float(np.sqrt(np.mean(delta**2)))==t['full16_rmse']
            assert t['reliable']==(t['k4_rmse']<.1)
            for camera in ('image','wrist_image'):assert np.array_equal(old['frames_'+camera][-1],new['frames_'+camera][0])
        target=tensor(records[c['id']]['current'],'current',71)
        for j,item in enumerate(records[p['id']]['future']):
            expected=distance(tensor(item,'future1',SEEDS[j]),target)
            np.testing.assert_allclose(expected,scores[i,j],rtol=2e-10,atol=2e-12)
        if i%20==0:print('INDEPENDENT_KV_RECHECK',i+1,flush=True)
    summary=read(raw/'SUMMARY.json')
    check_statistics(summary,scores,catalog)
    for filename,section in (('metrics.csv','table'),('per_task.csv','per_task')):
        with (raw/filename).open() as f:csvrows=list(csv.DictReader(f))
        assert len(csvrows)==len(summary[section])
        for actual,expected in zip(csvrows,summary[section]):
            assert actual=={k:'' if v is None else str(v) for k,v in expected.items()}
    result=dict(complete=True,raw=str(raw),inputs_sha256=INPUT_SHA,episodes=36,states=408,
        transitions=372,bundles=1860,seed_rows=900,task_rows=10800,candidates=180,
        summary_sha256=sha(raw/'SUMMARY.json'),analysis_complete_sha256=sha(raw/'ANALYSIS_COMPLETE.json'),
        best=summary['best'],scientific_review_complete=False)
    (HERE/'COLLECTION_VERIFIED.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
