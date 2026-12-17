"""SCO diagnostic timing on the existing three-method common episode cohort."""
import csv
import hashlib
import io
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'common_three_20261013_v1'
cohort=json.loads((OUT/'SUMMARY.json').read_text())
common={tuple(k) for k in cohort['identities']}
source=ROOT/'results/RUNTIME_PROFILE.csv'
raw=source.read_bytes()
(OUT/'INPUT_RUNTIME.csv').write_bytes(raw)
metrics=('policy_inference_ms','inference_ms','action_dit_ms','selector_ms')
groups=defaultdict(list)
seen=set();cold=defaultdict(int)
for row in csv.DictReader(io.StringIO(raw.decode())):
    key=(row['suite'],row['task_id'],row['condition'],int(row['episode_id']))
    if row['benchmark']!='robotwin' or key not in common:continue
    identity=(row['method'],key,int(row['plan']))
    assert identity not in seen,identity
    seen.add(identity)
    if row['cold_model_plan']=='True':
        cold[row['condition'],row['method']]+=1
        continue
    assert row['cold_model_plan']=='False'
    values={m:float(row[m]) for m in metrics}
    assert all(math.isfinite(x) and x>=0 for x in values.values())
    groups[row['condition'],row['method'],key].append(values)
results=[]
for condition in ('demo_clean','demo_randomized'):
    keys=sorted(k for k in common if k[2]==condition)
    for method in ('Full','B_shared_50','B_shared_25'):
        episodes=[groups[condition,method,k] for k in keys]
        assert all(episodes),('episode has no warm plans',condition,method)
        plans=[p for episode in episodes for p in episode]
        result=dict(condition=condition,method=method,episodes=len(keys),plans=len(plans),cold_plans_excluded=cold[condition,method])
        for metric in metrics:
            result[metric+'_episode_equal_mean']=statistics.mean(statistics.mean(p[metric] for p in e) for e in episodes)
            result[metric+'_plan_median']=statistics.median(p[metric] for p in plans)
        results.append(result)
for condition in ('demo_clean','demo_randomized'):
    baseline=next(r for r in results if r['condition']==condition and r['method']=='Full')
    for row in results:
        if row['condition']==condition:
            row['policy_latency_change_percent']=100*(row['policy_inference_ms_episode_equal_mean']/baseline['policy_inference_ms_episode_equal_mean']-1)
            row['action_latency_change_percent']=100*(row['action_dit_ms_episode_equal_mean']/baseline['action_dit_ms_episode_equal_mean']-1)
with (OUT/'COMMON_RUNTIME.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
metadata=dict(runtime_sha256=hashlib.sha256(raw).hexdigest(),cohort_sha256=hashlib.sha256((OUT/'SUMMARY.json').read_bytes()).hexdigest(),
              scope='Same initial episodes; closed-loop trajectories and plan counts differ. Exclude logged first model call only; episode-equal means. Audited eager instrumentation; not controlled production speedup.')
(OUT/'RUNTIME_METADATA.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(results),flush=True)
