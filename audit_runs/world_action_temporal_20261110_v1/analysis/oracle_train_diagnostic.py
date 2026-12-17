"""Post-screen diagnostic; training scenes only, no new fitted policy or test access."""
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def macro(rows,key):
    return statistics.mean(statistics.mean(r[key] for r in rows if r['task']==t) for t in sorted({r['task'] for r in rows}))

def main():
    entries=[];sources={};valid_count=0
    for task in read(ROOT/'PROTOCOL.json')['tasks']:
        for scene in (0,1,2):
            folder=ROOT/'data'/task/f'{scene:04d}';receipt=read(folder/'COMPLETE.json')
            sources[str(folder/'COMPLETE.json')]=sha(folder/'COMPLETE.json');errors=[]
            for i in range(receipt['plans']):
                fp=folder/f'{i:04d}.features.json';lp=folder/f'{i:04d}.labels.json'
                f=read(fp);lab=read(lp)
                assert sha(fp)==receipt['files'][fp.name]==lab['features_sha256']
                assert sha(lp)==receipt['files'][lp.name]
                assert f['scene_id']==scene and f['task']==task
                if f['history_valid']:errors.append(lab['errors_rmse8'])
            n=len(errors);valid_count+=n;forced=receipt['plans']-n
            k=min(n,max(0,math.floor(receipt['plans']*41/68+1e-12)-forced))
            gains=[low-high for low,high in errors]
            low=statistics.mean(e[0] for e in errors);high=statistics.mean(e[1] for e in errors)
            random=low-(k/n)*statistics.mean(gains)
            oracle=low-sum(sorted(gains,reverse=True)[:k])/n
            entries.append(dict(task=task,scene=scene,valid_plans=n,high_count=k,
                low_rmse=low,high_rmse=high,random_rmse=random,oracle_rmse=oracle,
                advantage=random-oracle,mean_calls=97+68*(k+forced)/receipt['plans']))
    totals={k:macro(entries,k) for k in ('low_rmse','high_rmse','random_rmse','oracle_rmse','advantage','mean_calls')}
    totals['relative_reduction_vs_random']=totals['advantage']/totals['random_rmse']
    output=dict(scope='Post-screen training-only diagnostic: twelve teacher165 episodes; task/episode-balanced means',
        interpretation='Oracle ranks true measured97-to165 gains with identical per-episode high counts. It is a hindsight upper bound on these fixed trajectories, not an online policy or an SR gain.',
        confirmation_accessed=False,valid_plans=valid_count,episodes=entries,macro=totals,source_receipts=sources,
        manifest_sha256=sha(ROOT/'MANIFEST.json'),script_sha256=sha(Path(__file__)))
    path=ROOT/'analysis/ORACLE_TRAIN_DIAGNOSTIC.json';temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
    print(json.dumps(totals))

if __name__=='__main__':main()
