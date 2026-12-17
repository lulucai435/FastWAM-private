"""One similarity table for all12 tasks; episode-separated expanded evaluation."""
import sys
from fractions import Fraction
import numpy as np
from common import ROOT,BASE,VIDEO,PRIOR,CAL,DATA,BUDGETS,read,dump,sha
sys.path.append(str(BASE))
from protocol import optimal_updates,schedule_score,validate_mask


def quotas(budget):
    f=Fraction(budget,100);mask=np.zeros((10,30),dtype=bool)
    for step in range(1,10):
        n=int(f*30*step+Fraction(1,2))-int(f*30*(step-1)+Fraction(1,2))
        for j in range(n):mask[step,(7*j+11*(step-1))%30]=True
    return (~mask).sum(0)


def solve(sim,budget):
    counts=quotas(budget);mask=np.ones((10,30),dtype=bool)
    for layer,count in enumerate(counts):
        if layer<3:
            tail,_=optimal_updates(sim[layer,1:,1:],int(count)-1)
            updates=[0]+[v+1 for v in tail]
        else:updates,_=optimal_updates(sim[layer],int(count))
        mask[updates,layer]=False
    repairs=[]
    for target in range(1,10):
        if not mask[target].all():continue
        options=[]
        for layer in range(30):
            old=np.flatnonzero(~mask[:,layer]).tolist()
            for donor in old:
                if donor==0 or (layer<3 and donor==1) or (~mask[donor]).sum()<=1:continue
                new=sorted(set(old)-{donor}|{target})
                options.append((schedule_score(sim[layer],old)-schedule_score(sim[layer],new),layer,donor))
        loss,l,d=min(options);mask[target,l]=False;mask[d,l]=True
        repairs.append(dict(layer=l,donor=d,target=target,loss=loss))
    validate_mask(mask);assert not mask[1,:3].any()
    assert np.array_equal((~mask).sum(0),counts)
    return mask,repairs


def main():
    assert not (ROOT/'MANIFEST.json').exists(),'Already sealed'
    pins={}
    def pin(p,h=None):
        v=sha(p);assert h is None or h==v,str(p);pins[str(p)]=v
    records=read(BASE/'INPUTS.json')['states']
    cal=[s for s in records if s['episode_rank']==0]
    sims=[]
    for s in cal:
        p=CAL/'features/calibration'/f"state_{s['id']:03d}"
        receipt=read(p/'COMPLETE.json');pin(p/'COMPLETE.json')
        pin(p/'similarities.npz',receipt['files']['similarities.npz'])
        with np.load(p/'similarities.npz') as x:sims.append(x['cosine'])
    assert len(sims)==36
    sim=np.mean(sims,axis=0,dtype=np.float64);np.save(ROOT/'similarity.npy',sim)
    plans={}
    for b in BUDGETS:
        mask,repairs=solve(sim,b)
        plans[str(b)]=dict(mask=mask.tolist(),updates_per_layer=(~mask).sum(0).tolist(),
            skipped=int(mask.sum()),total=300,repairs=repairs)
    dump(ROOT/'SCHEDULES.json',dict(calibration_ids=[s['id'] for s in cal],
        calibration_tasks=list(range(12)),similarity_sha256=sha(ROOT/'similarity.npy'),budgets=plans,
        common_prefix='step0 all30 + step1 first3; cached residual values reset every action chunk'))
    anchors={s['task_index']:s for s in cal if s['rollout_phase']=='early'}
    requested={}
    for task,s in anchors.items():
        block=s['task_block']
        assert s['episode_index']==block*500+20
        for split,offsets in [('train',[20]),('validation',[240]),('test',[100,320,480])]:
            for offset in offsets:requested[block*500+offset]=(task,block,split)
    episodes=[]
    with (DATA/'meta/episodes.jsonl').open() as f:
        for line in f:
            e=__import__('json').loads(line);eid=e['episode_index']
            if eid not in requested:continue
            task,block,split=requested[eid]
            path=DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet'
            vids=[DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{camera}/episode_{eid:06d}.mp4'
                  for camera in ('cam_high','cam_left_wrist','cam_right_wrist')]
            for p in [path,*vids]:pin(p)
            ep=dict(task_index=task,task_block=block,episode_index=eid,episode_length=e['length'],
                split=split,frames=list(range(0,e['length'],8)),parquet_path=str(path),video_paths=[str(p) for p in vids])
            old=[s for s in records if s['episode_index']==eid and s['rollout_phase']=='early']
            if old:
                ep['anchor']=old[0];pin(old[0]['file'],old[0]['observation_sha256'])
            episodes.append(ep)
    assert len(episodes)==60
    episodes.sort(key=lambda x:(x['task_index'],x['episode_index']))
    dump(ROOT/'COHORT.json',dict(episodes=episodes,states=sum(len(e['frames']) for e in episodes),
        groups={g:sum(len(e['frames']) for e in episodes if (e['split']=='test')==(g=='test')) for g in ('development','test')}))
    old_inputs=ROOT.parent/'dynamic_cache_budget_20261025_recovery_v1/INPUTS.json'
    reused=[s for s in read(old_inputs) if s['episode_index'] in requested and requested[s['episode_index']][2]!='test']
    pin(old_inputs)
    for s in reused:pin(s['file'],s['observation_sha256'])
    dump(ROOT/'REUSED_INPUTS.json',reused)
    for name,base in [('source_manifest.json',BASE),('experiment_manifest.json',BASE),('manifest.json',VIDEO)]:
        m=read(base/name);pin(base/name)
        for p,h in m['files'].items():pin(base/p,h)
        for p,h in m.get('base_files',{}).items():pin(BASE/p,h)
    for p in [BASE/'BASE_EXECUTION_MANIFEST.json',PRIOR/'budget_selectors.py',DATA/'meta/info.json']:
        pin(p)
    plan0=read(ROOT.parent/'dynamic_cache_budget_20261025_recovery_v1/plan.json')
    for group in ('development','test'):
        plan=dict(plan0,name=f'fastwam-global-dynamic-{group}-20261025-v1',
            command=f'timeout --signal=TERM --kill-after=60s 14400 bash {ROOT}/worker.sh {group}',
            max_running_seconds=14400,authorization='扩大范围，所有任务一张相似度表，不同预算ACS复用表，每次规划用指标给预算',
            scope=f'{group}: global12-task ACS bank with online budget selection and disjoint episode evaluation')
        dump(ROOT/'jobs'/group/'plan.json',plan);pin(ROOT/'jobs'/group/'plan.json')
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix in ('.py','.json','.sh','.npy'):pin(p)
    dump(ROOT/'MANIFEST.json',dict(files=pins))
    print('SEALED',len(pins),'files;',len(episodes),'episodes',flush=True)


if __name__=='__main__':main()
