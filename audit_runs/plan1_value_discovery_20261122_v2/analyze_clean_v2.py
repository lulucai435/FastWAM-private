import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import csv,importlib.util,time
import numpy as np
from io_utils import ROOT,AUD,read,write,sha,verify
spec=importlib.util.spec_from_file_location('fit_helpers',AUD/'initial_world_classifier_20261120_v1/fit_classifier.py');fit=importlib.util.module_from_spec(spec);spec.loader.exec_module(fit)

def auc(y,s):
 a=s[y==1];b=s[y==0]
 return float(np.mean((a[:,None]>b)+.5*(a[:,None]==b))) if len(a) and len(b) else None

def stats(a):
 a=np.asarray(a).reshape(32,14);v=a[:8]
 return np.r_[v.ravel(),np.sqrt(np.mean(v*v,axis=0)),np.max(np.abs(v),axis=0),np.sqrt(np.mean(np.diff(v,axis=0)**2,axis=0))]

def cluster_scores(x,y,z):
 best=None
 for seed in range(10):
  rng=np.random.default_rng(1700+seed);c=x[rng.choice(len(x),3,replace=False)].copy()
  for it in range(50):
   lab=((x[:,None]-c[None])**2).sum(-1).argmin(1)
   new=np.stack([x[lab==i].mean(0) if np.any(lab==i) else c[i] for i in range(3)])
   if np.allclose(c,new,rtol=0,atol=1e-10):break
   c=new
  sse=float(((x-c[lab])**2).sum())
  if best is None or sse<best[0]:best=(sse,c,lab)
 _,c,lab=best
 scores=[]
 for i in range(3):
  pos=float(((lab==i)&(y==1)).sum())/max(1,(y==1).sum());neg=float(((lab==i)&(y==0)).sum())/max(1,(y==0).sum())
  scores.append(pos/(pos+neg) if pos+neg else .5)
 return np.asarray(scores)[((z[:,None]-c[None])**2).sum(-1).argmin(1)]

def scalar_screen(x,y,z):
 # Training-only rank AUC, including orientation; deterministic first-column tie break.
 pos=x[y==1];neg=x[y==0]
 av=np.mean((pos[:,None,:]>neg[None,:,:])+.5*(pos[:,None,:]==neg[None,:,:]),axis=(0,1))
 j=int(np.argmax(np.abs(av-.5)));orient=1 if av[j]>=.5 else -1
 tr=orient*x[:,j:j+1];te=orient*z[:,j:j+1];scale=fit.fit_scaler(tr)
 return fit.predict_logistic(fit.transform_scaler(te,scale),fit.fit_logistic(fit.transform_scaler(tr,scale),y)),j,orient

def main():
 verify();(ROOT/'results_clean_v2').mkdir(exist_ok=True);rows=read(ROOT/'COHORT.json')['rows'];assert len(rows)==120
 reuse_mask=np.asarray(next(a['mask'] for a in read(ROOT/'SCHEDULES.json')['arms'] if a['calls']==97),dtype=bool)
 xs={k:[] for k in ['motion30','residual33','attention30','world_read30','action97','similarity300','difference232','error_full']};metrics=[];tri=np.triu(np.ones((10,10),bool),1)
 for row in rows:
  p=ROOT/'features'/row['state_id'];rec=read(p/'COMPLETE.json')
  for f,h in rec['files'].items():assert sha(f)==h
  m=read(p/'METRICS.json');metrics.append(m)
  with np.load(p/'DATA.npz') as d:
   xs['motion30'].append(stats(d['first_clean']))
   xs['residual33'].append(d['early_prefix33'].ravel())
   xs['attention30'].append(d['early_attention'].ravel())
   w=d['early_world_read'].astype(float);w=w/np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),1e-12);xs['world_read30'].append(w.ravel())
   xs['action97'].append(stats(d['action97']))
   xs['similarity300'].append(np.r_[d['cosine'][:,tri].ravel(),d['reuse97_relative_error'][reuse_mask]])
   xs['difference232'].append(stats(d['action165']-d['action97']))
   xs['error_full'].append(list(m['scalars'].values()))
 xs={k:np.asarray(v,float) for k,v in xs.items()}
 y=np.array([r['target'] for r in rows]);tasks=np.array([r['task'] for r in rows]);groups=np.array([r['group'] for r in rows]);assert y.sum()==7
 scalar_names=list(metrics[0]['scalars']);scalar=np.array([list(m['scalars'].values()) for m in metrics])
 # Descriptive, not predictive: distributions of predeclared global scalars.
 summaries={}
 for j,name in enumerate(scalar_names):
  summaries[name]={g:dict(n=int((groups==g).sum()),mean=float(scalar[groups==g,j].mean()),median=float(np.median(scalar[groups==g,j])),min=float(scalar[groups==g,j].min()),max=float(scalar[groups==g,j].max())) for g in ['rescued','not_rescued','sufficient97']}
 write(ROOT/'results_clean_v2/GROUP_SCALARS.json',summaries)
 table=[]
 for i,r in enumerate(rows):table.append(dict(task=r['task'],scene=r['scene_id'],group=r['group'],**metrics[i]['scalars']))
 with (ROOT/'results_clean_v2/SCENE_SCALARS.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
 scopes={'all120':np.arange(120),'failed18':np.where(groups!='sufficient97')[0],'positive_task40':np.where(np.isin(tasks,np.unique(tasks[y==1])))[0]}
 families={k:[k] for k in xs};families['early_joint33']=['motion30','residual33','attention30','world_read30'];families['quality97_world']=['action97','attention30','world_read30']
 configs={'task_only':([],True,'logistic')}
 for fam,parts in families.items():
  configs[fam]=(parts,False,'logistic');configs[fam+'+task']=(parts,True,'logistic')
 configs['attention_cluster30']=(['attention30'],False,'cluster')
 configs['early_scalar_screen33']=(['motion30','residual33','attention30'],False,'scalar')
 configs['diagnostic_scalar_screen']=(['similarity300','difference232','error_full'],False,'scalar')
 all_results=[];pred_rows=[];started=time.monotonic()
 for scope,indices in scopes.items():
  for validation in ['scene','task']:
   foldvalues=np.arange(len(indices)) if validation=='scene' else tasks[indices]
   outputs={name:np.full(len(indices),np.nan) for name in configs}
   choices={name:{} for name in configs}
   for fold in np.unique(foldvalues):
    test=np.where(foldvalues==fold)[0];train=np.where(foldvalues!=fold)[0];ii=indices[train];jj=indices[test];yy=y[ii]
    transformed={}
    if len(np.unique(yy))<2:
     for name in configs:outputs[name][test]=yy.mean()
     continue
    # Same train-only transforms reused across baseline/joint/additive models.
    for part,x in xs.items():
     state=fit.fit_pca(x[ii],n_components=4);transformed[part]=(fit.transform_pca(x[ii],state),fit.transform_pca(x[jj],state))
    vocab=sorted(set(tasks[ii]));task_train=fit.one_hot(tasks[ii],vocab);task_test=fit.one_hot(tasks[jj],vocab)
    for name,(parts,addtask,kind) in configs.items():
     if kind=='scalar':
      xx=np.column_stack([xs[k][ii] for k in parts]);zz=np.column_stack([xs[k][jj] for k in parts]);score,j,orient=scalar_screen(xx,yy,zz)
      choices[name][str(fold)]=dict(feature_index=j,orientation=orient)
     else:
      xx=np.column_stack([transformed[k][0] for k in parts]+([task_train] if addtask else []))
      zz=np.column_stack([transformed[k][1] for k in parts]+([task_test] if addtask else []))
      score=cluster_scores(xx,yy,zz) if kind=='cluster' else fit.predict_logistic(zz,fit.fit_logistic(xx,yy))
     outputs[name][test]=score
   for name,s in outputs.items():
    assert np.isfinite(s).all();yy=y[indices];gg=groups[indices];pick=s>=.5
    within=[auc(yy[tasks[indices]==t],s[tasks[indices]==t]) for t in np.unique(tasks[indices])];within=[v for v in within if v is not None]
    result=dict(scope=scope,validation=validation,model=name,auc=auc(yy,s),within_task_auc_mean=float(np.mean(within)) if within else None,rescued_selected=int((pick&(gg=='rescued')).sum()),rescued_total=int((gg=='rescued').sum()),unrescued_selected=int((pick&(gg=='not_rescued')).sum()),unrescued_total=int((gg=='not_rescued').sum()),sufficient_selected=int((pick&(gg=='sufficient97')).sum()),sufficient_total=int((gg=='sufficient97').sum()),selected=int(pick.sum()))
    all_results.append(result)
    for loc,i in enumerate(indices):pred_rows.append(dict(scope=scope,validation=validation,model=name,state_id=rows[i]['state_id'],task=tasks[i],scene=rows[i]['scene_id'],group=groups[i],score=float(s[loc]),selected=bool(pick[loc])))
   write(ROOT/'results_clean_v2'/('SCALAR_CHOICES_'+scope+'_'+validation+'.json'),choices)
   write(ROOT/'jobs/CLEAN_ANALYSIS_PROGRESS.json',dict(scope=scope,validation=validation,completed_comparisons=len(all_results),elapsed_s=round(time.monotonic()-started)))
   print('ANALYZED',scope,validation,flush=True)
 write(ROOT/'results_clean_v2/RESULTS.json',dict(groups={g:int((groups==g).sum()) for g in set(groups)},comparisons=all_results))
 for name,data in [('COMPARISONS.csv',all_results),('OOF_PREDICTIONS.csv',pred_rows)]:
  with (ROOT/'results_clean_v2'/name).open('w') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 drift=[m['replay165']['rmse8'] for m in metrics if m['replay165'] is not None]
 write(ROOT/'results_clean_v2/REPLAY_DIAGNOSTICS.json',dict(high_eager_vs_compiled_n=len(drift),rmse8_mean=float(np.mean(drift)),rmse8_max=float(np.max(drift)),original97_vectors_available=sum(m['source97_action_vector_available'] for m in metrics),note='Labels belong to original compiled rollouts; eager Full/action discrepancies are only diagnostic features.'))
 report(summaries,all_results)
 write(ROOT/'results_clean_v2/COMPLETE.json',dict(status='complete',states=120,comparisons=len(all_results),new_rollouts=0))

def report(summaries,results):
 lines=['# 首次plan升预算：三组初始状态的信号探索','','复用误差特征仅包含97实际跳过的203个位置，排除重算位置理论为零但可能有浮点舍入残差的量。只使用原120个场景，最终标签为7条首次升级救回、11条仍失败、102条原97成功。不混入额外3个救回场景。没有新跑rollout。','',
 '完整残差相似度表、97/165/Full动作误差是昂贵离线诊断；前30次世界读取/临时动作估计、前33次残差变化才是潜在早期信号。读取注意力仍有额外数学/访存成本。所有动作数值在归一化模型坐标中，Full不是专家GT。世界读取描述潜在图像区域，未提供物体姿态/接触几何。','',
 '每场景仅首次输入一行。各折的标准化/PCA/分类/标量选择均只用训练场景。固定PCA4、平衡L2逻辑回归、阈值0.5；报告全部族，不按结果挑最终赢家。task表示加入任务one-hot；task_only控制任务偏差。全数据比较的113负例指未观察到升级需求，不等价于已测高预算会失败。','',
 '|离线标量|7条救回均值|11条未救回均值|102条原成功均值|','|---|---:|---:|---:|']
 for name,s in summaries.items():lines.append(f"|{name}|{s['rescued']['mean']:.6f}|{s['not_rescued']['mean']:.6f}|{s['sufficient97']['mean']:.6f}|")
 for scope in ['all120','failed18','positive_task40']:
  lines+=['',f'## {scope}：按场景留出','', '|模型|AUC|任务内AUC均值|选中救回|选中仍失败|选中原成功|','|---|---:|---:|---:|---:|---:|']
  for r in results:
   if r['scope']!=scope or r['validation']!='scene':continue
   lines.append(f"|{r['model']}|{r['auc']:.3f}|{r['within_task_auc_mean']:.3f}|{r['rescued_selected']}/{r['rescued_total']}|{r['unrescued_selected']}/{r['unrescued_total']}|{r['sufficient_selected']}/{r['sufficient_total']}|")
 lines+=['','按任务留出和所有逐例预测见CSV。只有7个正例、18条已测失败场景，且已多轮观察；多特征探索结果是候选线索，不是独立泛化验证。不能从分类结果推算SR，也未测部署延迟。', '', '[全对照](COMPARISONS.csv) · [逐例留出预测](OOF_PREDICTIONS.csv) · [逐场景原始标量](SCENE_SCALARS.csv) · [数值回放差异](REPLAY_DIAGNOSTICS.json)']
 (ROOT/'results_clean_v2/REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
