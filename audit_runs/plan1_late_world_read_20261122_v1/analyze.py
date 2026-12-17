"""Frozen exploratory late-world comparisons; all transforms fit within folds."""
import csv,importlib.util
import numpy as np
from io_utils import ROOT,AUD,read,write,sha,verify
spec=importlib.util.spec_from_file_location('helpers',AUD/'plan1_value_discovery_20261122_v2/analyze_clean_v2.py')
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
fit,auc,stats=helpers.fit,helpers.auc,helpers.stats

def main():
 verify();rows=read(ROOT/'COHORT.json')['rows'];xs={}
 def add(k,x):xs.setdefault(k,[]).append(np.asarray(x,float).ravel())
 def normalized(w):return w/np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),1e-12)
 for r in rows:
  p=ROOT/'features'/r['state_id'];rec=read(p/'COMPLETE.json')
  for f,h in rec['files'].items():assert sha(f)==h
  with np.load(p/'DATA.npz') as d:
   add('action97',stats(d['action97']))
   for stem in ['attention','world_read','query_pattern']:
    a=d['early_'+stem].astype(float);b=d['late_'+stem].astype(float)
    if stem=='world_read':a,b=normalized(a),normalized(b)
    add('early_'+stem,a);add('late_'+stem,b);add('delta_'+stem,b-a)
 xs={k:np.array(v) for k,v in xs.items()};y=np.array([r['target'] for r in rows]);tasks=np.array([r['task'] for r in rows]);groups=np.array([r['group'] for r in rows])
 assert len(y)==120 and sum(y)==7
 families={k:[k] for k in xs}
 families['quality97_late']=['action97','late_attention','late_world_read']
 families['quality97_change']=['action97','delta_attention','delta_world_read']
 configs={'task_only':([],True)}
 for k,p in families.items():configs[k]=(p,False);configs[k+'+task']=(p,True)
 results=[];oof=[]
 for scope,ix in [('all120',np.arange(120)),('failed18',np.where(groups!='sufficient97')[0])]:
  for validation in ['scene','task']:
   ids=np.arange(len(ix)) if validation=='scene' else tasks[ix];scores={k:np.full(len(ix),np.nan) for k in configs}
   for fold in np.unique(ids):
    tr=ix[ids!=fold];te=ix[ids==fold];pc={};vocab=sorted(set(tasks[tr]))
    for k,x in xs.items():
     s=fit.fit_pca(x[tr],4);pc[k]=(fit.transform_pca(x[tr],s),fit.transform_pca(x[te],s))
    for k,(parts,task) in configs.items():
     a=np.column_stack([pc[p][0] for p in parts]+([fit.one_hot(tasks[tr],vocab)] if task else []))
     b=np.column_stack([pc[p][1] for p in parts]+([fit.one_hot(tasks[te],vocab)] if task else []))
     scores[k][ids==fold]=fit.predict_logistic(b,fit.fit_logistic(a,y[tr]))
   for k,s in scores.items():
    assert np.isfinite(s).all();picked=s>=.5;gg=groups[ix]
    results.append(dict(scope=scope,validation=validation,model=k,auc=auc(y[ix],s),rescued_selected=int((picked&(gg=='rescued')).sum()),unrescued_selected=int((picked&(gg=='not_rescued')).sum()),sufficient_selected=int((picked&(gg=='sufficient97')).sum())))
    for j,i in enumerate(ix):oof.append(dict(scope=scope,validation=validation,model=k,state_id=rows[i]['state_id'],task=rows[i]['task'],scene=rows[i]['scene_id'],group=groups[i],score=float(s[j]),selected=bool(picked[j])))
   print('ANALYZED',scope,validation,flush=True)
 write(ROOT/'results/RESULTS.json',dict(comparisons=results))
 for name,rr in [('COMPARISONS.csv',results),('OOF_PREDICTIONS.csv',oof)]:
  with (ROOT/'results'/name).open('w') as f:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
 lines=['# 固定97末步世界读取：离线信号探索','','120个初始场景，7条首plan升级救回、11条仍失败、102条97已成功。无新增rollout。末步指一次inference内部的第10个去噪步，不是rollout末次plan。','','PCA4、平衡L2逻辑回归、阈值0.5均固定；每折仅训练集拟合。早期/末期/变化量使用相同特征形式并列比较，全部报告。这是反复使用开发集的探索，不是独立验证。102条原成功轨迹升预算的结局仍未知。','','末步信号在完成97次计算后可用。拒绝97结果后，若复用公共首步30再走165剩余135，合计232次；当前离线采集没有实现在线回退。读出额外数学/访存延迟尚未计时。世界注意力不是动作正确性的直接标签。','']
 for scope in ['all120','failed18']:
  for mode in ['scene','task']:
   lines += [f'## {scope} / {mode} 留出','','|模型|AUC|选中救回|选中仍失败|选中97已成功|','|---|---:|---:|---:|---:|']
   for r in results:
    if r['scope']==scope and r['validation']==mode:lines.append(f"|{r['model']}|{r['auc']:.3f}|{r['rescued_selected']}|{r['unrescued_selected']}|{r['sufficient_selected']}|")
   lines.append('')
 (ROOT/'results/REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
 write(ROOT/'results/COMPLETE.json',dict(status='complete',states=120,comparisons=len(results),new_rollouts=0))
 write(ROOT/'jobs/PROGRESS.json',dict(phase='complete',completed=120,total=120,comparisons=len(results),new_rollouts=0))
if __name__=='__main__':main()
