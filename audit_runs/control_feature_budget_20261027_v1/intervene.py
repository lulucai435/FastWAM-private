"""Offline matched feature interventions; no oracle feature reaches a deployed router."""
import numpy as np
import torch
from experiment import *
from observations import Observer,energy_match,quantized_energy_match
from representations import load_rep

class Patch:
    def __init__(self,reference,bsf,sae,pca,selected,arm,random_basis):
        self.reference=reference;self.bsf=bsf;self.sae=sae;self.pca=pca
        self.selected=selected;self.arm=arm;self.random_basis=random_basis;self.stats={}
    @torch.no_grad()
    def __call__(self,current):
        ref=self.reference;difference=ref-current.float()
        bdelta=self.bsf.selected_delta(current.float(),ref,self.selected['bsf']['selected'])
        bsfa=(current.float()+bdelta).to(current.dtype)
        actual_b=bsfa.float()-current.float()
        if self.arm=='noop':changed=current.clone()
        elif self.arm=='full_hidden':changed=ref.to(current.dtype)
        elif self.arm=='bsf_selected':changed=bsfa
        else:
            if self.arm.startswith('sae'):
                raw=self.sae.selected_delta(current.float(),ref,self.selected['sae']['selected'])
            else:
                basis=self.pca.basis[:,:12] if self.arm.startswith('pca') else self.random_basis[int(self.arm[-1])]
                raw=(difference@basis)@basis.T
            changed=quantized_energy_match(current,raw,actual_b)
        delta=changed.float()-current.float();bnorm=actual_b.norm(dim=-1);norm=delta.norm(dim=-1)
        valid=bnorm>1e-8
        mismatch=(norm-bnorm).abs()/bnorm.clamp_min(1e-8)
        self.stats=dict(actual_delta_rms=float(delta.square().mean().sqrt()),
            bsf_delta_rms=float(actual_b.square().mean().sqrt()),
            intended_bsf_delta_rms=float(bdelta.square().mean().sqrt()),
            token_norm_relative_mismatch_mean=float(mismatch[valid].mean()) if valid.any() else 0.,
            matched_tokens_fraction_20percent=float((mismatch[valid]<=.2).float().mean()) if valid.any() else 1.,
            zero_bsf_tokens=int((~valid).sum()),intended_dimension=12)
        return changed

@torch.inference_mode()
def main():
    from model_io import load_model,inputs
    from runtime import ActionLoop,adapt_infer
    from video_policy import PromptCache
    assert checked(ROOT/'fit')
    out=ROOT/'interventions';out.mkdir(exist_ok=True)
    if checked(out):return
    artifact=read(ROOT/'fit/SELECTION.json');protocol=read(ROOT/'PROTOCOL.json')
    rows=records('test');chosen=[]
    for task in sorted({s['task_index'] for s in rows}):
        subset=[s for s in rows if s['task_index']==task]
        chosen.extend(subset[i] for i in sorted({0,(len(subset)-1)//2,len(subset)-1}))
    arms=protocol['intervention']['arms'];plan=read(DYNAMIC/'SCHEDULES.json')['budgets']['50']['mask']
    if all(checked(out/f"{s['id']:05d}") for s in chosen):model=None
    else:
        model,meta=load_model(out);model.encode_prompt=PromptCache(model.encode_prompt)
        dump(out/'RUNTIME.json',dict(**meta,diagnostic_only=True))
        bsf=load_rep(SITES[-1],'bsf','cuda');sae=load_rep(SITES[-1],'sae','cuda');pca=load_rep(SITES[-1],'pca','cuda')
        d=bsf.mean.shape[-1];basis=[]
        for seed in range(3):
            generator=torch.Generator(device='cpu').manual_seed(20261027+seed)
            matrix=torch.randn(d,12,generator=generator).cuda()
            basis.append(torch.linalg.qr(matrix,mode='reduced')[0])
    for s in chosen:
        target=out/f"{s['id']:05d}"
        if checked(target):continue
        assert checked(state_dir('test',s['id']));target.mkdir(exist_ok=True)
        with np.load(state_dir('test',s['id'])/'arrays.npz') as saved:
            ref=torch.from_numpy(saved['targets'][0].copy()).cuda()[None]
            full=saved['actions'][0].copy();base=saved['actions'][2].copy();prefix=saved['prefix'].copy();probe=saved['probe19'].copy()
        kw=inputs(s);results=[];actions=[]
        for arm in arms:
            patch=Patch(ref,bsf,sae,pca,artifact['patch_features'],arm,basis)
            obs=Observer(patch);infer=adapt_infer(model,ActionLoop(model,mask=plan,observer=obs))
            a=infer(**kw)['action'].float().numpy().copy()
            assert np.isfinite(a).all() and obs.patch_calls==1
            px,pf=obs.features()
            assert np.array_equal(px,prefix) and np.array_equal(pf,probe),'Intervention leaked backward into prefix'
            if arm=='noop':assert np.array_equal(a,base),'No-op does not reproduce cached action'
            delta=a[:8]-full[:8];baseerr=float(np.sqrt(np.mean((base[:8]-full[:8])**2)))
            rmse=float(np.sqrt(np.mean(delta**2)))
            results.append(dict(arm=arm,rmse8=rmse,baseline_rmse8=baseerr,
                rmse_reduction=baseerr-rmse,**patch.stats))
            actions.append(a)
        dump(target/'RESULTS.json',dict(state=s,results=results,selection_sha256=sha(ROOT/'fit/SELECTION.json')))
        save_npz(target/'actions.npz',actions=np.stack(actions),full=full,baseline=base)
        seal(target,['RESULTS.json','actions.npz'])
        progress=dict(stage='intervene',state=s['id'],task=s['task_index'],arms=len(arms))
        dump(ROOT/'jobs/pilot/PROGRESS.json',progress);print('PATCH_PROGRESS',progress,flush=True)
    from evaluate import task_bootstrap
    records_all=[read(out/f"{s['id']:05d}"/'RESULTS.json') for s in chosen]
    summaries={};tasks=np.array([s['task_index'] for s in chosen])
    for arm in arms:
        rr=[next(v for v in r['results'] if v['arm']==arm) for r in records_all]
        summaries[arm]=dict(mean_rmse8=float(np.mean([v['rmse8'] for v in rr])),
            rmse_reduction=task_bootstrap(np.array([v['rmse_reduction'] for v in rr]),tasks),
            mean_actual_delta_rms=float(np.mean([v['actual_delta_rms'] for v in rr])),
            mean_norm_mismatch=float(np.mean([v['token_norm_relative_mismatch_mean'] for v in rr])),
            mean_matched_tokens_fraction_20percent=float(np.mean([v['matched_tokens_fraction_20percent'] for v in rr])))
    dump(out/'RESULTS.json',dict(states=len(chosen),arms=summaries,sr_measured=False,
        interpretation='Diagnostic single-site mediation; report BF16 matching errors; no causal claim about task success',
        selection_sha256=sha(ROOT/'fit/SELECTION.json')))
    seal(out,['RESULTS.json','RUNTIME.json'],state_receipts={str(out/f"{s['id']:05d}"/'COMPLETE.json'):sha(out/f"{s['id']:05d}"/'COMPLETE.json') for s in chosen})
    print('INTERVENTIONS_COMPLETE',len(chosen),flush=True)

if __name__=='__main__':main()
