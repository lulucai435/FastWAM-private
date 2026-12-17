"""Independent completion evidence checks; no inference and no metadata-only success."""
import json,math
from pathlib import Path


def finite_number(value):
    return isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value)


def valid_plan(plan,method):
    if plan.get('method')!=method or plan.get('layer_calls')!=[10]*30:return False
    if not all(finite_number(plan.get(k)) and plan[k]>=0 for k in ('inference_ms','action_dit_ms','selector_ms')):return False
    if method=='Full':return plan.get('selector_prepare_calls')==0 and plan.get('mask_hash')=='full'
    h=plan.get('mask_hash','')
    return plan.get('selector_prepare_calls')==1 and len(h)==64 and all(c in '0123456789abcdef' for c in h)


def preflight_evidence(path,benchmark,manifest):
    if not path.exists():return False
    data=json.loads(path.read_text());video=98 if benchmark=='libero' else 120
    if data.get('passed') is not True or data.get('checkpoint_stats_prototype_verified') is not True:return False
    if data.get('code_sha')!=manifest['code_sha'] or data.get('prototype_sha')!=manifest['assets'][benchmark]['prototype_sha']:return False
    checks=data.get('checks',[])
    if len(checks)!=8:return False
    labels={x.get('label') for x in checks}
    if not {'full_selector_vs_plain','runtime_full_vs_plain'}<=labels:return False
    for check in checks:
        if not all(finite_number(check.get(k)) and 0<=check[k]<=limit for k,limit in [('rmse',1e-5),('max_abs',1e-4)]):return False
    shapes=data.get('shapes',{})
    if set(shapes)!=set(map(str,range(30))):return False
    for shape in shapes.values():
        if shape.get('q')!=[1,32,3072] or shape.get('k')!=[1,video+32,3072] or shape.get('v')!=[1,video+32,3072]:return False
        if shape.get('mask')!=[32,video+32] or shape.get('video_tokens')!=video or shape.get('action_tokens')!=32:return False
    plans=data.get('runtime_plans',[])
    if len(plans)!=7 or [x.get('method') for x in plans]!=['Full']+['B_shared_50']*3+['B_shared_25']*3:return False
    if not all(valid_plan(p,p['method']) for p in plans):return False
    for keep in ([49,25] if benchmark=='libero' else [60,30]):
        file=path.parent/f'qkv_keep{keep}.json'
        if not file.exists():return False
        rows=json.loads(file.read_text())
        expected={(l,m,d) for l in (0,15,29) for m in ('full','random','A_shared','A','B_shared','B') for d in ('torch.float32','torch.bfloat16')}
        if len(rows)!=36 or {(r['layer'],r['mode'],r['dtype']) for r in rows}!=expected:return False
        for row in rows:
            if row.get('keep')!=keep or not all(finite_number(row.get(k)) and row[k]>=0 for k in ('relative_l2','max_abs')):return False
            if row['dtype']=='torch.bfloat16' and (row['relative_l2']>.02 or row['max_abs']>.25):return False
    return True


def smoke_evidence(root,benchmark,manifest):
    path=root/f'runs/smoke/{benchmark}';marker=path/'STAGE_COMPLETE.json'
    if not marker.exists():return False
    data=json.loads(marker.read_text());methods=['Full','B_shared_50','B_shared_25']
    n=3 if benchmark=='libero' else 4
    if data.get('code_sha')!=manifest['code_sha'] or data.get('episodes_per_method')!=n or data.get('methods')!=methods:return False
    expected={(m,s,t,c,0) for m in methods for s,t,c in (
        [('libero_spatial','0','standard'),('libero_spatial','3','standard'),('libero_90','0','standard')] if benchmark=='libero' else
        [('robotwin',t,c) for t in ('adjust_bottle','click_bell') for c in ('demo_clean','demo_randomized')])}
    actual=set()
    for f in path.rglob('*.json'):
        if not f.stem.isdigit() or f.parent.name not in ('standard','demo_clean','demo_randomized'):continue
        row=json.loads(f.read_text());key=(row['method'],row['suite'],str(row['task_id']),row['condition'],row['episode_id'])
        if key in actual or key not in expected or row.get('code_sha')!=manifest['code_sha']:return False
        if not isinstance(row.get('success'),bool) or row.get('num_replans')!=len(row.get('runtime',[])) or not row['num_replans']:return False
        if not all(valid_plan(p,row['method']) for p in row['runtime']):return False
        actual.add(key)
    return actual==expected


def resume_evidence(root,benchmark,manifest):
    """Require real before/after artifacts and the successful rerun exit status."""
    import hashlib
    marker=root/f'RESUME_VERIFIED_{benchmark}.json'
    if not marker.exists():return False
    try:
        reference=json.loads(marker.read_text())
        path=root/reference['evidence']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=reference['sha256']:return False
        data=json.loads(path.read_text())
        if data['code_sha']!=manifest['code_sha'] or data['benchmark']!=benchmark:return False
        if not data['passed'] or data['returncode']!=0 or not data['command']:return False
        if data['real_completed_episodes']!=(9 if benchmark=='libero' else 12):return False
        if not data['before'] or data['before']!=data['after']:return False
        if data['end_unix']<data['start_unix']:return False
        for name,evidence in data['after'].items():
            file=root/name
            if file.stat().st_size!=evidence['bytes'] or file.stat().st_mtime_ns!=evidence['mtime_ns']:return False
            sha=hashlib.sha256()
            with file.open('rb') as stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b''):sha.update(chunk)
            if sha.hexdigest()!=evidence['sha256']:return False
        return True
    except (OSError,KeyError,TypeError,ValueError):return False
