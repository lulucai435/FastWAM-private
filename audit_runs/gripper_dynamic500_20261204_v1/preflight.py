"""Check all paired scene IDs, masked budgets, and real-signal decision histories."""
import json
import sys
from itertools import groupby
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'routes'))
from common import bank, existing_pair, pair_path, read, sha, write
from gripper_control import Controller, random_windows

def runs(flags):
    return sorted(sum(1 for _ in run) for high,run in groupby(flags) if high)

def main():
    audits=ROOT.parent
    replay=read(audits/'gripper_budget_replay_20261204_v1/results.json')['episodes']['fixed97']
    history={(r['task'],r['scene']):r for r in replay}
    cohort=read(ROOT/'COHORT.json')
    shards=read(ROOT/'SHARDS.json')
    assert sorted(sum(shards.values(),[]))==sorted(cohort['tasks']) and len(cohort['tasks'])==50
    control=read(audits/'fixed68_all50_20261202_v1/paired_latency_final500.json')
    assert control['record_order']==['full300','fixed97','fixed68']
    baselines={}
    for c in control['cases']:
        task,i=c['task'],c['scene']
        scene=cohort['tasks'][task][i]
        assert scene['scene']==i and scene['seed']==existing_pair(task,i)['scene_seed']
        assert scene['pair_sha256']==c['pair_sha256']==sha(pair_path(task,i))
        row=read(c['records'][2])
        assert row['arm']=='fixed68' and row['pair_sha256']==c['pair_sha256']
        table=baselines.setdefault(task,[])
        assert i==len(table)
        table.append(dict(scene=i,pair_sha256=c['pair_sha256'],success=row['success'],path=c['records'][2]))
        bank(task,'edge')
        if (task,i) not in history:continue
        arc=read(c['records'][1])
        edge=Controller('edge',task,i,c['pair_sha256'])
        ahead=Controller('anticipate',task,i,c['pair_sha256'])
        tail=None
        flags=[]
        for j,p in enumerate(arc['plans']):
            opening=edge.decode_opening(p['proprio'][0])
            flags.append(edge.decide(j,opening)['budget']==150)
            ahead.decide(j,opening,tail)
            tail=ahead.decode_tail(p['action'][8:16])
        ref=history[task,i]
        assert len(flags)==ref['plans'] and sum(flags)==ref['either_3']
        assert ahead.high_count==ref['anticipate_or_either_3']
        pos=random_windows(flags,c['pair_sha256'])
        assert runs(flags)==runs([k in pos for k in range(len(flags))])
    assert len(history)==499 and all(len(x)==10 for x in baselines.values())
    assert sum(row['success'] for t in baselines.values() for row in t)==455
    write(ROOT/'BASELINES.json',baselines)
    print('500 paired scene hashes and controls verified; reproduced both policies and placebo doses on 499 real traces')

if __name__=='__main__':
    main()
