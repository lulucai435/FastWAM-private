"""One-time supervisor for the three frozen job shards; exit after all 1,500 receipts."""
from collections import Counter
import fcntl
import json
import time
from submit import cli, reconcile
from worker import ROOT, ARMS, POLICIES, now, read, write


def monitor():
    receipts = {}
    baselines = read(ROOT/'BASELINES.json')
    while True:
        counts = {a:Counter() for a in POLICIES}
        for arm in POLICIES:
            for p in (ROOT/'runs'/arm).glob('*/episodes/[0-9][0-9][0-9][0-9].json'):
                signature = p.stat().st_mtime_ns
                if p not in receipts or receipts[p][0] != signature:
                    r=read(p)
                    base=baselines[r['task']][r['canonical_scene_id']]
                    assert r['pair_sha256']==base['pair_sha256'] and r['arm']==arm
                    high=sum(x['budget']==150 for x in r['plans'])
                    assert r['total_layer_calls']==68*r['replans']+82*high
                    counts_row=dict(scored=1,success=int(r['success']),fixed68=int(base['success']),
                                    gained=int(r['success'] and not base['success']),lost=int(base['success'] and not r['success']),
                                    plans=r['replans'],high=high,layer_calls=r['total_layer_calls'],
                                    selection_model_ms=r['total_selection_and_model_ms'])
                    if arm=='random':
                        counts_row['dose_shortfall']=r['random_reference']['high_count']-high
                    receipts[p]=(signature,counts_row)
                counts[arm].update(receipts[p][1])
        snapshot={'checked':now(),'target_per_arm':500,'arms':{a:dict(c) for a,c in counts.items()},'jobs':{}}
        try:
            for shard in ARMS:
                folder=ROOT/'jobs'/shard
                original=read(folder/'STATUS.json')
                resumed=folder/'RESUMED_JOB.json'
                current=read(resumed) if resumed.exists() else original
                desc=json.loads(cli('describe',current['job'],'--workspace-name','share-space-01e','-o','json'))
                snapshot['jobs'][shard]={'job':current['job'],'state':desc['state']}
                if desc['state']=='FAILED' and not resumed.exists():
                    path=folder/'WORKER_STATUS.json'
                    progress=read(path) if path.exists() else {}
                    if not progress.get('errors'):
                        reconcile(shard,False,original['job'])
        except Exception as exc:
            snapshot['cluster_error']=str(exc)[:1000]
        write(ROOT/'LIVE_STATUS.json',snapshot)
        if all(c['scored']==500 for c in counts.values()) and (ROOT/'RESULTS.json').exists():
            if all(read(ROOT/'RESULTS.json').get(a,{}).get('scored')==500 for a in POLICIES):
                return
        if len(snapshot['jobs'])==len(ARMS) and all(x['state'] in {'FAILED','SUCCEEDED','STOPPED','DELETED'} for x in snapshot['jobs'].values()):
            if not any((ROOT/'jobs'/s/'RESUMED_JOB.json').exists() and read(ROOT/'jobs'/s/'RESUMED_JOB.json')['job']!=snapshot['jobs'][s]['job'] for s in ARMS):
                return
        time.sleep(60)


if __name__=='__main__':
    with (ROOT/'jobs/monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        monitor()
