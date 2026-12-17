"""Sealed inputs, exact-budget offline ACS and calibration-only schedule construction."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPLITS = {'calibration': 0, 'validation': 1, 'test': 2}
FRACTIONS = (25, 50, 75)
EPS = 1e-8


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str)+'\n')
    os.replace(temp, path)


def csv_write(path, rows):
    if not rows:
        return
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    with temp.open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader(); w.writerows(rows)
    os.replace(temp, path)


def csv_read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def states(split):
    if split not in SPLITS:
        raise ValueError(split)
    return sorted((s for s in read(ROOT/'INPUTS.json')['states'] if s['episode_rank']==SPLITS[split]),
                  key=lambda s:s['id'])


def validate_splits():
    groups = {k: states(k) for k in SPLITS}
    episodes = {}
    for split, records in groups.items():
        assert len(records) == 36
        assert len({s['task_index'] for s in records}) == 12
        assert len({s['id'] for s in records}) == 36
        episodes[split] = {(s['task_index'],s['episode_index']) for s in records}
        for task in range(12):
            part = [s for s in records if s['task_index']==task]
            assert len(part)==3 and {s['rollout_phase'] for s in part}=={'early','middle','late'}
        for s in records:
            assert sha(s['file'])==s['observation_sha256'], s['file']
    for a in groups:
        for b in groups:
            if a!=b:
                assert not episodes[a]&episodes[b]
    return groups


def verify_code():
    for manifest in ['source_manifest.json','experiment_manifest.json']:
        for name, digest in read(ROOT/manifest)['files'].items():
            assert sha(ROOT/name)==digest, (manifest,name)


def identity():
    return dict(experiment_sha256=sha(ROOT/'experiment_manifest.json'),
                input_manifest_sha256=sha(ROOT/'INPUTS.json'),
                source_manifest_sha256=sha(ROOT/'source_manifest.json'))


def seal(folder, names, **metadata):
    folder = Path(folder)
    dump(folder/'COMPLETE.json', dict(identity=identity(), files={n:sha(folder/n) for n in names}, **metadata))


def verified(folder):
    folder = Path(folder)
    if not (folder/'COMPLETE.json').exists():
        return False
    receipt = read(folder/'COMPLETE.json')
    assert receipt['identity']==identity(), f'Incompatible evidence: {folder}'
    for name, digest in receipt['files'].items():
        assert sha(folder/name)==digest, (folder,name)
    return receipt


def fixed_mask(fraction):
    return np.asarray(read(ROOT/'skip_schedule.json')[f'{fraction/100:g}']['mask_step_by_layer'], dtype=bool)


def validate_mask(mask, fraction=None):
    a = np.asarray(mask)
    assert a.shape==(10,30) and a.dtype==bool
    assert not a[0].any() and not a.all(axis=1).any()
    if fraction is not None:
        expected = fixed_mask(fraction)
        assert np.array_equal(a.sum(axis=0), expected.sum(axis=0)), 'Per-layer budget changed'
    return tuple(tuple(bool(x) for x in row) for row in a)


def schedule_score(sim, updates):
    return sum(float(sim[a,a:b].sum()) for a,b in zip(updates, list(updates[1:])+[len(sim)]))


def optimal_updates(similarity, count):
    """Exact contiguous segmentation; starts at zero, lexicographic tie breaking."""
    sim = np.asarray(similarity,dtype=np.float64)
    n = len(sim)
    assert sim.shape==(n,n) and np.isfinite(sim).all() and 1<=count<=n
    costs = {(a,b):float(sim[a,a:b].sum()) for a in range(n) for b in range(a+1,n+1)}
    dp = {(1,end):(costs[0,end],(0,)) for end in range(1,n+1)}
    for k in range(2,count+1):
        for end in range(k,n+1):
            best = None
            for start in range(k-1,end):
                prev,path=dp[k-1,start]
                value=(prev+costs[start,end], path+(start,))
                if best is None or value[0]>best[0] or (value[0]==best[0] and value[1]<best[1]):
                    best=value
            dp[k,end]=best
    return list(dp[count,n][1]),float(dp[count,n][0])


def repair_empty_steps(mask, similarities):
    """Preserve per-layer budgets; choose minimum loss same-layer update swap."""
    mask=np.array(mask,dtype=bool,copy=True)
    changes=[]
    for target in range(1,len(mask)):
        if not mask[target].all():
            continue
        options=[]
        for layer in range(mask.shape[1]):
            old=np.flatnonzero(~mask[:,layer]).tolist()
            old_score=schedule_score(similarities[layer],old)
            for donor in old:
                if donor==0 or (~mask[donor]).sum()<=1:
                    continue
                new=sorted(set(old)-{donor}|{target})
                loss=old_score-schedule_score(similarities[layer],new)
                options.append((loss,layer,donor,new))
        if not options:
            raise ValueError('Cannot preserve budget and retain computation at each step')
        loss,layer,donor,new=min(options,key=lambda x:(x[0],x[1],x[2]))
        mask[target,layer]=False; mask[donor,layer]=True
        changes.append(dict(layer=layer,from_step=donor,to_step=target,score_loss=loss))
    assert not mask.all(axis=1).any()
    return mask,changes


def solve_mask(similarities, fraction):
    sim=np.asarray(similarities,dtype=np.float64)
    assert sim.shape==(30,10,10) and np.isfinite(sim).all()
    full_per_layer=(~fixed_mask(fraction)).sum(axis=0)
    mask=np.ones((10,30),dtype=bool)
    initial_score=0.
    for layer in range(30):
        updates,score=optimal_updates(sim[layer],int(full_per_layer[layer]))
        mask[updates,layer]=False; initial_score+=score
    mask,changes=repair_empty_steps(mask,sim)
    validate_mask(mask,fraction)
    return mask,dict(repairs=changes,score_before_repair=initial_score,
        score_after_repair=sum(schedule_score(sim[l],np.flatnonzero(~mask[:,l]).tolist()) for l in range(30)))


def load_schedule(path, task=None):
    obj=read(path)
    claimed=obj.pop('schedule_sha256')
    assert canonical_hash(obj)==claimed,'Schedule hash mismatch'
    assert obj['identity']==identity()
    assert obj['calibration_split']=='calibration'
    allowed={s['id']:s['observation_sha256'] for s in states('calibration')}
    assert all(allowed.get(int(i))==h for i,h in obj['calibration_inputs'].items())
    item=obj['plans']['global' if task is None else str(task)]
    mask=validate_mask(item['mask_step_by_layer'],obj['nominal_skip_percent'])
    return mask,claimed


def build_schedules(attempt):
    """Only this function fits schedules; it has no validation/test input path."""
    attempt=Path(attempt)
    out=attempt/'schedules'
    if verified(out):
        return
    out.mkdir(exist_ok=True)
    records=states('calibration')
    features={}
    for s in records:
        d=attempt/'features'/'calibration'/f"state_{s['id']:03d}"
        receipt=verified(d)
        assert receipt and receipt['state_id']==s['id'] and receipt['split']=='calibration'
        with np.load(d/'similarities.npz',allow_pickle=False) as arrays:
            features[s['id']]=arrays['cosine'].copy()
    filenames=[]
    for method in ['fixed','global','task','single']:
        groups={'global':records} if method in ['fixed','global'] else {
            str(t):[s for s in records if s['task_index']==t and (method!='single' or s['rollout_phase']=='early')]
            for t in range(12)}
        for fraction in FRACTIONS:
            obj=dict(identity=identity(),method=method,nominal_skip_percent=fraction,
                calibration_split='calibration',calibration_inputs={str(s['id']):s['observation_sha256'] for g in groups.values() for s in g},
                score='mean-state cosine; interval anchored at most recent update',plans={})
            for key, group in groups.items():
                sim=np.mean(np.stack([features[s['id']] for s in group]),axis=0,dtype=np.float64)
                if method=='fixed':
                    mask,extra=fixed_mask(fraction),dict(repairs=[])
                else:
                    mask,extra=solve_mask(sim,fraction)
                obj['plans'][key]=dict(mask_step_by_layer=mask.tolist(),
                    updates_per_layer=(~mask).sum(axis=0).tolist(),skipped_invocations=int(mask.sum()),
                    calibration_ids=[s['id'] for s in group],**extra)
            obj['schedule_sha256']=canonical_hash(obj)
            name=f'{method}_{fraction}.json'; dump(out/name,obj); filenames.append(name)
    seal(out,filenames,calibration_ids=[s['id'] for s in records],validation_read=False,test_read=False)


def gate(error, fixed_error, latency, full_latency):
    ratio=error['mean_rmse']/max(fixed_error['mean_rmse'],EPS)
    reduction=1-latency/full_latency
    checks=dict(mean_rmse_improves_30pct=ratio<=.70,
                p90_rmse_not_worse=error['p90_rmse']<=fixed_error['p90_rmse'],
                wall_reduces_10pct=reduction>=.10)
    return dict(passed=all(checks.values()),checks=checks,rmse_ratio=ratio,wall_reduction=reduction)
