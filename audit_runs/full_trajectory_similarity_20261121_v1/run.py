import json,hashlib,importlib.util,sys,time,traceback,fcntl
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;AUD=ROOT.parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def score(s,m):
 a=np.zeros(30,dtype=int);v=0.
 for t in range(10):
  a[~m[t]]=t;v+=s[np.arange(30),a,t].sum(dtype=np.float64)
 return float(v)
def main():
 for p,h in read(ROOT/'MANIFEST.json')['files'].items():assert sha(p)==h,p
 spec=importlib.util.spec_from_file_location('trajectory_runtime',AUD/'corrected_budget_frontier_20261108_v1/run_experiment.py');rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt);rt.import_runtime()
 torch=rt.torch;torch.set_num_threads(8);assert torch.cuda.is_available()
 (ROOT/'runtime').mkdir(exist_ok=True);model,metadata=rt.load_model(ROOT/'runtime');write(ROOT/'RUNTIME.json',metadata)
 masks={r['name']:np.asarray(r['mask'],bool) for r in read(ROOT/'SCHEDULES.json')['arms']}
 loops={n:rt.ActionLoop(model,mask=m.tolist(),compiled=False) for n,m in masks.items()}
 class Observer:
  def reset(self):self.values=[[] for _ in range(30)];self.count=0
  def __call__(self,t,l,before,after,residual,skip):
   assert not skip and (t,l)==divmod(self.count,30);self.count+=1
   self.values[l].append(residual.detach().float().cpu().numpy().reshape(-1).copy())
  def finish(self):
   assert self.count==300
   sims=[];norms=[]
   for vals in self.values:
    x=np.stack(vals);norm=np.linalg.norm(x,axis=1);s=x@x.T/np.maximum(norm[:,None]*norm[None,:],1e-16)
    low=norm<1e-8;s[low[:,None]|low[None,:]]=0;s[low[:,None]&low[None,:]]=1
    sims.append(np.clip(s,-1,1));norms.append(norm)
   self.values=[];return np.stack(sims),np.stack(norms)
 obs=Observer();full=rt.ActionLoop(model,observer=obs)
 class Capture:
  def __call__(self,*args):self.args=args;return full(*args)
 capture=Capture();infer=rt.adapt_infer(model,capture)
 noise=torch.randn((1,32,14),generator=torch.Generator().manual_seed(42))
 rows=read(ROOT/'COHORT.json')['states'];start=time.monotonic();done=0;verified=False
 with torch.inference_mode():
  for r in rows:
   folder=ROOT/'states'/f"episode_{r['episode_index']:06d}_plan_{r['plan_index']:03d}";receipt=folder/'COMPLETE.json'
   if receipt.exists():
    rec=read(receipt)
    for p,h in rec['files'].items():assert sha(p)==h
    done+=1;continue
   folder.mkdir(parents=True,exist_ok=True);cpu=rt.load_cpu(r);cpu['initial_noise']=noise.clone();obs.reset()
   reference=rt.array(infer(**rt.stage(cpu))['action']);s,norms=obs.finish();args=capture.args
   if not verified:
    native=rt.array(rt.ActionLoop(model)(*args));np.testing.assert_array_equal(native,reference);verified=True
    write(ROOT/'TRACE_VALIDATION.json',dict(full_observer_matches_native_exactly=True,noise_sha256=hashlib.sha256(noise.numpy().tobytes()).hexdigest()))
   actions={'full':reference};metrics={}
   for name,loop in loops.items():
    actions[name]=rt.array(loop(*args));metrics[name]=dict(score=score(s,masks[name]),errors=rt.errors(actions[name],reference))
   np.savez_compressed(folder/'DATA.npz',cosine=s,norms=norms,**actions)
   result=dict(state=r,metrics=metrics,gain=metrics['global50']['score']-metrics['terminal_plain_b97']['score'],rmse_improvement=metrics['terminal_plain_b97']['errors']['rmse8']-metrics['global50']['errors']['rmse8'])
   write(folder/'METRICS.json',result);write(receipt,dict(files={str(p):sha(p) for p in [folder/'DATA.npz',folder/'METRICS.json']},input_sha256=r['observation_sha256']))
   done+=1;write(ROOT/'PROGRESS.json',dict(completed=done,total=len(rows),episode=r['episode_index'],plan=r['plan_index'],elapsed_s=time.monotonic()-start));print('DONE',done,len(rows),r['episode_index'],r['plan_index'],flush=True)
   capture.args=None;del args,cpu,s,norms,actions
 import subprocess
 subprocess.run([sys.executable,'-B',str(ROOT/'analyze.py')],check=True)
 write(ROOT/'COMPLETE.json',dict(states=done,total=len(rows),status='complete'))
if __name__=='__main__':
 (ROOT/'jobs').mkdir(exist_ok=True)
 with (ROOT/'jobs/worker.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:main()
  except BaseException as e:
   write(ROOT/'FAILED.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
