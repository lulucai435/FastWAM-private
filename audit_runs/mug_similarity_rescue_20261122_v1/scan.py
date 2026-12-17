import importlib.util,time
import numpy as np
from common import ROOT,BASE,read,write,sha,verify,selected_cases,load_episode
from selection import select_windows

def main():
 verify()
 controls=[]
 for c in selected_cases('hanging_mug','controls'):
  r=load_episode('hanging_mug','search',c['case_id']);assert r and not r['success'];controls.append((c,r))
 spec=importlib.util.spec_from_file_location('probe_runtime',ROOT.parent/'corrected_budget_frontier_20261108_v1/run_experiment.py')
 rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt);rt.import_runtime()
 torch=rt.torch;torch.set_num_threads(8);assert torch.cuda.is_available()
 (ROOT/'scan/runtime').mkdir(parents=True,exist_ok=True)
 model,meta=rt.load_model(ROOT/'scan/runtime');write(ROOT/'scan/RUNTIME.json',meta)
 class Observer:
  def reset(self):self.values=[[] for _ in range(30)];self.count=0
  def __call__(self,t,l,before,after,residual,skip):
   assert not skip and (t,l)==divmod(self.count,30);self.count+=1
   self.values[l].append(residual.detach().float().cpu().numpy().reshape(-1).copy())
  def finish(self):
   assert self.count==300
   sims=[]
   for values in self.values:
    x=np.stack(values);norm=np.linalg.norm(x,axis=1);s=x@x.T/np.maximum(norm[:,None]*norm[None,:],1e-16)
    low=norm<1e-8;s[low[:,None]|low[None,:]]=0;s[low[:,None]&low[None,:]]=1;sims.append(np.clip(s,-1,1))
   self.values=[];return np.stack(sims)
 obs=Observer();full=rt.ActionLoop(model,observer=obs)
 class Capture:
  def __call__(self,*args):self.args=args;return full(*args)
 capture=Capture();infer=rt.adapt_infer(model,capture)
 arms=read(ROOT/'SCHEDULES.json')['arms'];loops={a['calls']:rt.ActionLoop(model,mask=a['mask']) for a in arms}
 mask=np.triu(np.ones((10,10),bool),1);noise=torch.randn((1,32,14),generator=torch.Generator().manual_seed(42))
 records=[];validated=False;started=time.monotonic();total=sum(len(r['plans']) for _,r in controls)
 with torch.inference_mode():
  for c,r in controls:
   for p in r['plans']:
    index=p['planning_index'];folder=ROOT/'scan'/f"scene{c['scene_id']}"/f'plan{index+1:03d}';receipt=folder/'COMPLETE.json'
    if receipt.exists():
     for f,h in read(receipt)['files'].items():assert sha(f)==h
     records.append(read(folder/'METRICS.json'));continue
    assert sha(p['inputs_path'])==p['inputs_sha256'];folder.mkdir(parents=True,exist_ok=True)
    with np.load(p['inputs_path']) as d:
     cpu=dict(prompt=str(d['prompt'].item()),input_image=torch.from_numpy(d['input_image'].copy()),proprio=torch.from_numpy(d['proprio'].copy()),initial_noise=noise.clone())
     original=d['action'].copy().reshape(32,14)
    obs.reset();reference=rt.array(infer(**rt.stage(cpu))['action']);s=obs.finish();args=capture.args
    if not validated:
     np.testing.assert_array_equal(rt.array(rt.ActionLoop(model)(*args)),reference);validated=True
     write(ROOT/'scan/TRACE_VALIDATION.json',dict(observer_matches_native_exactly=True,seed=42))
    actions={str(b):rt.array(loop(*args)) for b,loop in loops.items()}
    layer_means=s[:,mask].mean(axis=1,dtype=np.float64)
    row=dict(scene=c['scene_id'],plan=index+1,mean_cosine=float(layer_means.mean()),adjacent_cosine=float(np.diagonal(s,offset=1,axis1=1,axis2=2).mean(dtype=np.float64)),layer_means=layer_means.tolist(),input_path=p['inputs_path'],input_sha256=p['inputs_sha256'],rmse97=rt.errors(actions['97'],reference),rmse165=rt.errors(actions['165'],reference),offline97_vs_saved_compiled97=rt.errors(actions['97'],original))
    # Backend differences are diagnostic only; selected windows use raw cosine exclusively.
    np.savez_compressed(folder/'DATA.npz',cosine=s,full=reference,low97=actions['97'],high165=actions['165'])
    write(folder/'METRICS.json',row);write(receipt,dict(files={str(f):sha(f) for f in [folder/'DATA.npz',folder/'METRICS.json']}));records.append(row)
    write(ROOT/'scan/PROGRESS.json',dict(completed=len(records),total=total,scene=c['scene_id'],plan=index+1,elapsed_s=time.monotonic()-started));print('SCAN',len(records),total,flush=True)
    capture.args=None;del args,cpu,actions
 write(ROOT/'scan/ALL_PLANS.json',records)
 import csv
 with (ROOT/'scan/ALL_PLANS.csv').open('w') as f:
  keys=['scene','plan','mean_cosine','adjacent_cosine'];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in records)
 selections=[];cases=[]
 for c,control in controls:
  rr=sorted([r for r in records if r['scene']==c['scene_id']],key=lambda r:r['plan'])
  assert [r['plan'] for r in rr]==list(range(1,len(control['plans'])+1))
  selected=select_windows([r['mean_cosine'] for r in rr]);selections.append(dict(scene=c['scene_id'],**selected))
  for name,start,width in selected['windows']:
   new=dict(c);new.pop('budget',None)
   new.update(case_id=4+len(cases),phase='interventions',kind='window',arm='window165',name=name,start=start,width=width,window_plan_numbers1=list(range(start+1,start+width+1)),control_indices=[c['case_id']],selection_scene=c['scene_id'])
   cases.append(new)
 assert len(cases)==20
 # These files are frozen before the intervention worker starts; never update after outcomes.
 assert not (ROOT/'SELECTION_COMPLETE.json').exists()
 write(ROOT/'SELECTION.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL.json'),scan_sha256=sha(ROOT/'scan/ALL_PLANS.json'),selections=selections))
 write(ROOT/'SELECTED_CASES.json',dict(tasks={'hanging_mug':cases}))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(13,8),sharey=True)
 for ax,sel in zip(axes.flat,selections):
  rr=sorted([r for r in records if r['scene']==sel['scene']],key=lambda r:r['plan']);x=[r['plan'] for r in rr];y=[r['mean_cosine'] for r in rr]
  ax.plot(x,y,lw=1.2);ax.axhline(sel['threshold20'],ls=':',color='gray',label='20% quantile')
  ax.axvline(sel['valley_plan1'],color='red',label='Selected valley');ax.axvline(sel['ordinary_plan1'],color='green',label='Ordinary control')
  ax.set_title(f"Hanging mug | canonical scene {sel['scene']}");ax.set_xlabel('Closed-loop fixed97 plan index');ax.set_ylabel('Raw mean residual cosine');ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.suptitle('Four failed fixed97 rollouts: windows selected before intervention outcomes');fig.tight_layout();fig.savefig(ROOT/'scan/similarity_curves.png',dpi=170);fig.savefig(ROOT/'scan/similarity_curves.pdf');plt.close(fig)
 write(ROOT/'SELECTION_COMPLETE.json',dict(cases_sha256=sha(ROOT/'SELECTED_CASES.json'),selection_sha256=sha(ROOT/'SELECTION.json'),selected_before_interventions=True,states=len(records)))
 print('SELECTION_COMPLETE',selections,flush=True)
if __name__=='__main__':main()
