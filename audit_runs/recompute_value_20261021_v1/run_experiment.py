"""Collect counterfactual labels, freeze probes, then evaluate held-out tasks once."""
import argparse,json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'action_residual_acs_20261019_v1'
sys.path.insert(1,str(BASE))
import numpy as np
import torch
from protocol import read,dump,sha
from model_io import load_model,inputs,deviation
from legacy_runtime import ActionLoop,adapt_infer
from features import SITES,LAYERS,STEPS,prepare_world,available,oracle_metrics
from value_runtime import ValueLoop
from predictors import GROUPS,matrix,fit,predict,shuffled_world,metrics,Policy,correlation


def verify():
    manifest=read(ROOT/'manifest.json')
    for n,h in manifest['files'].items():assert sha(ROOT/n)==h,n
    for n,h in manifest['base_files'].items():assert sha(BASE/n)==h,n
    return sha(ROOT/'manifest.json')


class Capture:
    def __init__(self,model):self.loop=ActionLoop(model);self.args=None
    def __call__(self,*args):self.args=args;return self.loop(*args)


def action(result):return result[0].detach().float().cpu()


def seal(folder,identity,names):
    dump(folder/'COMPLETE.json',dict(manifest_sha=identity,files={n:sha(folder/n) for n in names}))


@torch.inference_mode()
def collect(model,state,folder,identity):
    folder.mkdir(parents=True,exist_ok=False);start=time.time()
    cap=Capture(model);ref=adapt_infer(model,cap)(**inputs(state))['action'];args=cap.args
    trace=ValueLoop(model,collect=True);observed=action(trace(*args))
    assert torch.equal(observed,ref),'Observational path changed native output'
    world=prepare_world(args[3],args[4],args[5]);rows=[];actions={'native':ref.numpy()};null={}
    for l in LAYERS:
        for t in STEPS:
            value=action(ValueLoop(model,intervention=(l,t,t))(*args))
            null[l,t]=value;actions[f'null_{l}_{t}']=value.numpy()
    for l,t,age in SITES:
        current=trace.trace[t,l];old=trace.trace[t-age,l]
        a,b,c=available(model,l,t,age,current['x'],old['x'],current['q'],old['q'],old['res'],world[l])
        value=action(ValueLoop(model,intervention=(l,t,t-age))(*args))
        result=deviation(value,ref)
        assert result['finite']
        row=dict(state_id=state['id'],task=state['task_index'],episode_rank=state['episode_rank'],
                 phase=state['rollout_phase'],layer=l,step=t,age=age,A=a,B=b,C=c,
                 oracle=oracle_metrics(current['res'],old['res']),
                 null_rmse=deviation(null[l,t],ref)['rmse'],
                 vs_null_rmse=deviation(value,null[l,t])['rmse'],**result)
        rows.append(row);actions[f'age{age}_{l}_{t}']=value.numpy()
    after=action(ActionLoop(model)(*args));assert torch.equal(after,ref)
    dump(folder/'rows.json',rows)
    np.savez_compressed(folder/'actions.npz',**actions)
    dump(folder/'checks.json',dict(state=state,native_trace_exact=True,native_after_exact=True,
        labels=len(rows),null_controls=len(null),elapsed=time.time()-start,
        input_sha=state['observation_sha256']))
    seal(folder,identity,['rows.json','actions.npz','checks.json'])
    model._audit_runner=None
    print('LABEL_STATE_COMPLETE',state['id'],len(rows),'seconds',time.time()-start,flush=True)
    return rows


@torch.inference_mode()
def combined(model,state,policies):
    cap=Capture(model);ref=adapt_infer(model,cap)(**inputs(state))['action'];args=cap.args
    rows=[]
    for name,policy in policies.items():
        loop=ValueLoop(model,policy=policy);value=action(loop(*args));e=deviation(value,ref)
        assert e['finite'] and sum(r['skip'] for r in loop.decisions)==9
        again=action(loop(*args));assert torch.equal(value,again),'Policy cache not reset'
        rows.append(dict(state_id=state['id'],task=state['task_index'],group=name,
            decisions=loop.decisions,skip_count=9,total_layer_calls=300,**e))
    assert torch.equal(action(ActionLoop(model)(*args)),ref)
    model._audit_runner=None
    return rows


def summarize(out,sets,bundle,selection,combined_rows):
    summaries={};prediction_arrays={}
    thresholds={}
    for site in SITES:
        cell=[r for r in sets['train'] if (r['layer'],r['step'],r['age'])==site]
        thresholds[site]=dict(cos_low=float(np.quantile([r['oracle'][0] for r in cell],.25)),
            cos_high=float(np.quantile([r['oracle'][0] for r in cell],.75)),
            error_low=float(np.quantile([r['rmse'] for r in cell],.25)),
            error_high=float(np.quantile([r['rmse'] for r in cell],.75)))
    mismatches=[]
    for split,rows in sets.items():
        x=matrix(rows);summaries[split]={}
        for group in GROUPS:
            value=shuffled_world(x,rows,{'train':411,'validation':412,'heldout_tasks':413}[split]) if group=='C_shuffled' else x
            pred=predict(bundle[group],value)
            summaries[split][group]=metrics(rows,pred)
            prediction_arrays[split+'_'+group]=pred
        summaries[split]['raw_diagnostics']={
            'cosine_spearman':correlation([r['oracle'][0] for r in rows],[r['rmse'] for r in rows]),
            'residual_rmse_spearman':correlation([r['oracle'][2] for r in rows],[r['rmse'] for r in rows]),
            'mean_age_zero_error':float(np.mean([r['null_rmse'] for r in rows])),
            'fraction_within_1p1x_age_zero_error':float(np.mean([r['rmse']<=1.1*r['null_rmse'] for r in rows])),
            'cosine_vs_null_spearman':correlation([r['oracle'][0] for r in rows],[r['vs_null_rmse'] for r in rows])}
        for r in rows:
            q=thresholds[r['layer'],r['step'],r['age']]
            kind=None
            if r['oracle'][0]<=q['cos_low'] and r['rmse']>=q['error_high']:kind='high_similarity_high_error'
            if r['oracle'][0]>=q['cos_high'] and r['rmse']<=q['error_low']:kind='low_similarity_low_error'
            if kind:mismatches.append(dict(split=split,kind=kind,thresholds=q,
                **{k:r[k] for k in ('state_id','task','layer','step','age','rmse','null_rmse','vs_null_rmse','oracle')}))
    task_rows=[]
    for split,rows in sets.items():
        if split=='train':continue
        for task in sorted({r['task'] for r in rows}):
            subset=[r for r in rows if r['task']==task]
            task_rows.append(dict(split=split,task=task,
                B=metrics(subset,predict(bundle['B'],matrix(subset))),
                C=metrics(subset,predict(bundle['C'],matrix(subset)))))
    csummary=[]
    for split in ('validation','heldout_tasks'):
        for group in ('A','B','C'):
            values=[r['rmse'] for r in combined_rows if r['split']==split and r['group']==group]
            csummary.append(dict(split=split,group=group,n=len(values),mean=float(np.mean(values)),
                                 p90=float(np.quantile(values,.9))))
    held=summaries['heldout_tasks'];v=summaries['validation']
    gate=dict(validation_C_log_mse_at_least_10pct_better=v['C']['log_mse']<=.9*v['B']['log_mse'],
        heldout_C_log_mse_at_least_10pct_better=held['C']['log_mse']<=.9*held['B']['log_mse'],
        heldout_C_beats_shuffled=held['C']['log_mse']<held['C_shuffled']['log_mse'],
        heldout_task_wins=sum(r['C']['log_mse']<r['B']['log_mse'] for r in task_rows if r['split']=='heldout_tasks'))
    dump(out/'summary.json',dict(prediction=summaries,task_comparisons=task_rows,
        combined=csummary,evidence_checks=gate,selection=selection))
    dump(out/'mismatches.json',mismatches)
    np.savez_compressed(out/'predictions.npz',**prediction_arrays)
    lines=['# Whole-layer recomputation value diagnostic','',
      '8 development tasks; 4 tasks excluded from this experiment’s fitting and selection. All inputs are historical research data.',
      'Frozen BF16 FastWAM; H32/N10; 72 states; 48 age-positive single interventions and 18 age-zero reconstruction controls per state.',
      'A: site/step/age. B: A + pre-layer input/query drift + cached residual magnitude. C: B + fixed video-KV statistics and 32-key query probes.',
      'Predictors: three fixed-seed, width-64 random-feature ridge probes per group, identical learned coefficient count and regularization search. Main WAM weights remain frozen.',
      'C_shuffled permutes world features within site/step/age and split. Oracle groups require the current residual and are diagnostic-only.',
      'All feature normalization and predictor fitting use train only; penalty selection uses development-task held-out episodes; models are sealed before collecting held-out-task labels.',
      'Primary target: log RMSE against native final actions. Age-zero controls expose BF16 residual subtract/add reconstruction effects; no subtraction of noise floors is treated as unbiased.',
      '', '| Split | Group | Log MSE | Spearman | Within-site Spearman | Lowest-half single-error |',
      '|---|---|---:|---:|---:|---:|']
    for split in ('validation','heldout_tasks'):
        for g in GROUPS:
            m=summaries[split][g]
            lines.append(f"|{split}|{g}|{m['log_mse']:.5f}|{m['spearman']}|{m['within_site_spearman_mean']}|{m['lowest_half_single_error']:.7f}|")
    lines+=['','## Actual combined trajectories','','| Split | Policy | N | Mean action RMSE | P90 |','|---|---|---:|---:|---:|']
    for r in csummary:lines.append(f"|{r['split']}|{r['group']}|{r['n']}|{r['mean']:.7f}|{r['p90']:.7f}|")
    lines+=['','Combined policies decide sequentially using current perturbed-trajectory features, not full-trajectory labels. Each skips exactly three of six candidate layers at steps 3/6/9 (9 of 300 calls). Thresholds are train prediction medians; forced budget decisions are logged.',
      'This small-budget test is not Global50 and is not a speed comparison. Feature/probe/CPU decision overhead is not optimized. No SR or end-to-end speedup is measured.',
      'Lowest-half selection above is an offline ranking diagnostic, not an executable schedule; actual combined results are separate.',
      'Do not infer world-specific benefit from pooled correlation or C outperforming A alone. Inspect C vs B, shuffled controls, per-task outcomes and age-zero effects.',
      'mismatches.json identifies within-site high-similarity/high-error and low-similarity/low-error cases using quartile thresholds learned exclusively from train, with age-zero errors alongside.',
      '', 'Evidence checks (descriptive, not statistical proof):',json.dumps(gate,indent=2)]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--attempt',required=True);a=p.parse_args()
    assert a.attempt.replace('_','').replace('-','').isalnum()
    ident=verify();out=ROOT/'attempts'/a.attempt;out.mkdir(parents=True,exist_ok=False)
    config=read(ROOT/'config.json');states=read(ROOT/'inputs.json')['states']
    dump(out/'ATTEMPT.json',dict(manifest_sha=ident,started=time.time(),config=config))
    def split(s):
        if s['task_index'] in config['heldout_tasks']:return 'heldout_tasks'
        return 'train' if s['episode_rank']==0 else 'validation'
    sets={name:[] for name in ('train','validation','heldout_tasks')};combined_rows=[]
    try:
        model,meta=load_model(out);dump(out/'runtime.json',meta)
        for name in ('train','validation'):
            for s in states:
                if split(s)!=name:continue
                dump(out/'CURRENT.json',dict(stage='collect_'+name,state=s['id']))
                sets[name].extend(collect(model,s,out/'labels'/f"state_{s['id']:03d}",ident))
        bundle,selection=fit(sets['train'],sets['validation'])
        dump(out/'models.json',bundle);dump(out/'selection.json',selection)
        dump(out/'MODEL_FROZEN.json',dict(models_sha=sha(out/'models.json'),selection_sha=sha(out/'selection.json'),
            train_tasks=config['development_tasks'],heldout_tasks=config['heldout_tasks'],time=time.time()))
        policies={g:Policy(g,bundle[g],sets['train']) for g in ('A','B','C')}
        for name in ('validation','heldout_tasks'):
            assert sha(out/'models.json')==read(out/'MODEL_FROZEN.json')['models_sha']
            for s in states:
                if split(s)!=name:continue
                if name=='heldout_tasks':
                    sets[name].extend(collect(model,s,out/'labels'/f"state_{s['id']:03d}",ident))
                result=combined(model,s,policies)
                for row in result:row['split']=name
                combined_rows.extend(result)
                dump(out/'combined.json',combined_rows)
                print('COMBINED_COMPLETE',name,s['id'],flush=True)
        assert [len(sets[n]) for n in ('train','validation','heldout_tasks')]==[1152]*3
        assert len(combined_rows)==144
        summarize(out,sets,bundle,selection,combined_rows)
        seal(out,ident,['models.json','selection.json','MODEL_FROZEN.json','summary.json','mismatches.json','combined.json','predictions.npz','REPORT.md'])
        dump(out/'FINISHED.json',dict(manifest_sha=ident,states=72,single_interventions=3456,
            age_zero_controls=1296,combined_trajectories=144,report_sha=sha(out/'REPORT.md'),completed=time.time()))
    except BaseException as e:
        dump(out/'INCOMPLETE.json',dict(error=repr(e),time=time.time()));raise


if __name__=='__main__':main()
