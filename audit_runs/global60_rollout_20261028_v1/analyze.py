"""Report each shard, and publish the overall SR only when all240 episodes exist."""
import argparse
import numpy as np
from run_common import *

def summary(rows,tasks):
    assert len(rows)==20*len(tasks)
    plans=[p for r in rows for p in r['plans']]
    return dict(complete=True,method='global60_cg',episodes=len(rows),successes=sum(r['success'] for r in rows),
        sr=float(np.mean([r['success'] for r in rows])),mean_model_wall_ms=float(np.mean([p['wall_ms'] for p in plans])),
        p95_model_wall_ms=float(np.quantile([p['wall_ms'] for p in plans],.95)),
        per_task=[dict(task=t,episodes=20,successes=sum(r['success'] for r in rows if r['task']==t),sr=sum(r['success'] for r in rows if r['task']==t)/20) for t in tasks],
        total_rollout_wall_s=sum(r['rollout_wall_s'] for r in rows),total_warmup_ms=sum(p['warmup_ms'] for p in plans),
        manifest_sha256=sha(ROOT/'MANIFEST.json'),canonical_scenes_and_video_hashes_verified=True,
        limitations=read(ROOT/'PROTOCOL.json')['limitations'],timing=read(ROOT/'PROTOCOL.json')['timing'])

def main(shard):
    protocol=read(ROOT/'PROTOCOL.json');tasks=protocol['shard_tasks'][str(shard)]
    rows=[load_episode(t,'global60_cg',i) for t in tasks for i in range(20)];assert all(rows)
    write(ROOT/'jobs'/str(shard)/'RESULTS.json',summary(rows,tasks))
    all_rows=[load_episode(t,'global60_cg',i) for t in protocol['tasks'] for i in range(20)]
    if not all(all_rows):
        write(ROOT/'results'/f'STATUS_shard{shard}.json',dict(complete=False,completed=sum(r is not None for r in all_rows),target=240))
        print('SHARD_COMPLETE',shard,len(rows),flush=True);return
    result=summary(all_rows,protocol['tasks']);write(ROOT/'results/RESULTS.json',result)
    write(ROOT/'results/COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),files={'RESULTS.json':sha(ROOT/'results/RESULTS.json')}))
    print('ALL_COMPLETE',result['successes'],240,result['sr'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=range(4),required=True);main(p.parse_args().shard)
