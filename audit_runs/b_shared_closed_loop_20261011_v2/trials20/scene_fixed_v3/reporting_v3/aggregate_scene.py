"""Audit every required cell. Execute analysis on SCO, never fill missing SR with zero."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,random,statistics
from collections import defaultdict
from pathlib import Path
from evidence import valid_plan, preflight_evidence, smoke_evidence, resume_evidence
from pair_evidence import canonical_pair_evidence

METHODS=['Full','B_shared_50','B_shared_25']
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']

def write_csv(path,rows,fields=None):
    if fields is None: fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def mean(v):return statistics.mean(v) if v else None

def aggregate(root):
    out=root/'results';out.mkdir(exist_ok=True)
    manifest=json.loads((root/'EXECUTION_MANIFEST.json').read_text())
    budget_file=root/'TRIAL_BUDGET.json'
    budget=json.loads(budget_file.read_text()) if budget_file.exists() else None
    lib_trials=20 if budget else 50
    rob_trials=20 if budget else 100
    if budget: assert budget['episodes_per_task_condition']==20 and budget['episode_ids']==list(range(20))
    recovery_path=root/'recovery_v1/RECOVERY_MANIFEST.json'
    recovery=json.loads(recovery_path.read_text()) if recovery_path.exists() else None
    if recovery:
        assert recovery['base_code_sha']==manifest['code_sha']
        packed=json.dumps(recovery['files'],sort_keys=True,separators=(',',':')).encode()
        assert hashlib.sha256(packed).hexdigest()==recovery['recovery_code_sha']
        for name,sha in recovery['files'].items():
            assert hashlib.sha256((recovery_path.parent/name).read_bytes()).hexdigest()==sha,name
    native=root/'robotwin_source/third_party/RoboTwin/task_config/_eval_step_limit.yml'
    tasks=[x.split(':')[0] for x in native.read_text().splitlines() if x.strip() and not x.startswith('#')]
    assert len(tasks)==len(set(tasks))==50
    compat=root/'runs/smoke/libero/LIBERO_COMPATIBILITY.json'
    extension=compat.exists() and json.loads(compat.read_text()).get('libero_90',{}).get('tasks')==90
    expected={}
    for suite in SUITES+(['libero_90'] if extension else []):
        for task in range(90 if suite=='libero_90' else 10):
            for method in METHODS: expected[('libero',suite,str(task),'standard',method)]=lib_trials
    for task in tasks:
        for condition in ['demo_clean','demo_randomized']:
            for method in METHODS:expected[('robotwin','robotwin',task,condition,method)]=rob_trials
    records={};issues=[];pair_checks=[];pair_valid={}
    for stage in ['standard','libero90']:
        # Start traversal at each benchmark directory so adopted symlinked data is included.
        for file in (p for benchmark in ('libero','robotwin') for p in (root/'runs'/stage/benchmark).rglob('*.json')):
            if not file.stem.isdigit() or file.parent.name not in ('standard','demo_clean','demo_randomized'):continue
            row=json.loads(file.read_text())
            key=(row['benchmark'],row['suite'],str(row['task_id']),row['condition'],row['method'])
            identity=(*key,row['episode_id'])
            assert key in expected,(file,key)
            assert 0<=row['episode_id']<expected[key]
            assert identity not in records,('Duplicate episode',identity)
            assert row['code_sha']==manifest['code_sha'],('Source drift',file)
            if 'recovery_code_sha' in row:
                assert row['benchmark']=='libero' and recovery
                assert row['recovery_code_sha']==recovery['recovery_code_sha'],('Recovery source drift',file)
            assert row['checkpoint_sha']==manifest['assets'][row['benchmark']]['checkpoint_sha']
            assert row['prototype_sha']==manifest['assets'][row['benchmark']]['prototype_sha']
            assert row['protocol_sha']==manifest['protocol_sha']
            assert isinstance(row['success'],bool) and row['num_replans']>0 and row['episode_steps']>0
            assert row['num_replans']==len(row['runtime'])
            check=canonical_pair_evidence(root,stage,row)
            pair_checks.append({'identity':identity,**check})
            pair_valid[identity]=check['verified']
            if not check['verified']:issues.append(f'Canonical initialization evidence missing or invalid: {identity}')
            records[identity]=(row,file)
    grouped=defaultdict(list)
    for key,(row,file) in records.items():grouped[key[:-1]].append(row)
    task_rows=[]
    for key,count in expected.items():
        b,s,t,c,method=key;rows=grouped[key];n=len(rows);success=sum(x['success'] for x in rows)
        seen_key=f'{s}/{t}' if b=='libero' else t
        seen=seen_key in manifest['calibration_tasks'][b]
        assert all(x['task_seen_by_calibration']==seen for x in rows)
        task_rows.append({'benchmark':b,'scope':'libero90' if s=='libero_90' else 'standard','suite':s,'task_id':t,
            'task_name':rows[0]['task_name'] if rows else t,'condition':c,'method':method,
            'task_seen_by_calibration':seen,'successes':success,'completed_episodes':n,'expected_episodes':count,
            'missing_episodes':count-n,'complete':n==count,'sr':success/count if n==count else None,
            'observed_partial_sr':success/n if n else None})
        if n!=count:issues.append(f'{b}/{s}/{t}/{c}/{method}: {n}/{count} episodes; SR incomplete.')
    lib=[x for x in task_rows if x['benchmark']=='libero'];rob=[x for x in task_rows if x['benchmark']=='robotwin']
    write_csv(out/'LIBERO_SR.csv',lib);write_csv(out/'ROBOTWIN_SR.csv',rob)
    flat=[];timings=[]
    for row,file in records.values():
        flat.append({k:v for k,v in row.items() if k not in ('runtime','rng_after_episode')})
        for p in row['runtime']:
            assert valid_plan(p,row['method']), ('Invalid selector lifecycle',file)
            assert all(math.isfinite(float(p[k])) and float(p[k])>=0 for k in ('inference_ms','action_dit_ms','selector_ms','policy_inference_ms'))
            timings.append({**{k:row[k] for k in ('benchmark','suite','task_id','condition','method','episode_id')},
                **p,'cold_model_plan':p['global_plan']==0})
    write_csv(out/'PER_EPISODE_RESULTS.csv',flat,fields=None if flat else ['benchmark','suite','task_id','condition','method','episode_id','success'])
    write_csv(out/'RUNTIME_PROFILE.csv',timings,fields=list(timings[0]) if timings else ['benchmark','method','inference_ms','action_dit_ms','selector_ms','policy_inference_ms'])
    summary=[];paired=[]
    for b in ['libero','robotwin']:
        scopes=['standard']+(['libero90'] if b=='libero' and extension else [])
        for scope in scopes:
            for condition in (['standard'] if b=='libero' else ['demo_clean','demo_randomized']):
                for partition in ['all','calibration_seen','selector_unseen']:
                    base=[x for x in task_rows if x['benchmark']==b and x['scope']==scope and x['condition']==condition and
                        (partition=='all' or x['task_seen_by_calibration']==(partition=='calibration_seen'))]
                    for method in METHODS:
                        group=[x for x in base if x['method']==method]
                        if not group:continue
                        complete=all(x['complete'] for x in group)
                        macro=mean([x['sr'] for x in group]) if complete else None
                        full=[x for x in base if x['method']=='Full']
                        full_macro=mean([x['sr'] for x in full]) if all(x['complete'] for x in full) else None
                        summary.append({'benchmark':b,'scope':scope,'condition':condition,'partition':partition,'method':method,
                            'tasks':len(group),'complete_tasks':sum(x['complete'] for x in group),
                            'successes':sum(x['successes'] for x in group),'completed_episodes':sum(x['completed_episodes'] for x in group),
                            'expected_episodes':sum(x['expected_episodes'] for x in group),'macro_task_sr':macro,
                            'delta_vs_full_pp':100*(macro-full_macro) if macro is not None and full_macro is not None else None})
                    for method in METHODS[1:]:
                        groups=[x for x in base if x['method']==method];diffs=[];discord_plus=discord_minus=npaired=0
                        all_complete=all(x['complete'] for x in base)
                        for task in groups:
                            taskdiff=[]
                            for i in range(task['expected_episodes']):
                                prefix=(b,task['suite'],task['task_id'],condition)
                                f=records.get((*prefix,'Full',i));p=records.get((*prefix,method,i))
                                if not f or not p:continue
                                f,p=f[0],p[0]
                                for key in ['initial_state_or_scene_seed','instruction','policy_seed','checkpoint_sha','prototype_sha','code_sha']:
                                    assert f[key]==p[key],('Pair mismatch',prefix,i,key)
                                if not (pair_valid[(*prefix,'Full',i)] and pair_valid[(*prefix,method,i)]):
                                    all_complete=False
                                    continue
                                d=int(p['success'])-int(f['success']);taskdiff.append(d);npaired+=1
                                discord_plus+=d==1;discord_minus+=d==-1
                            if len(taskdiff)==task['expected_episodes']:diffs.append(mean(taskdiff))
                        low=high=None
                        if all_complete and diffs:
                            rng=random.Random(20261011)
                            boot=sorted(100*mean(rng.choices(diffs,k=len(diffs))) for _ in range(2000))
                            low,high=boot[49],boot[1949]
                        paired.append({'benchmark':b,'scope':scope,'condition':condition,'partition':partition,'method':method,
                            'paired_episodes':npaired,'completed_paired_tasks':len(diffs),'expected_tasks':len(groups),
                            'full_fail_pruned_success':discord_plus,'full_success_pruned_fail':discord_minus,
                            'delta_pp':100*mean(diffs) if all_complete and diffs else None,'task_bootstrap95_low_pp':low,
                            'task_bootstrap95_high_pp':high,'bootstrap_samples':2000,'complete':all_complete})
    suites=[]
    for suite in SUITES+(['libero_90'] if extension else []):
        full=[x for x in lib if x['suite']==suite and x['method']=='Full']
        baseline=mean([x['sr'] for x in full]) if all(x['complete'] for x in full) else None
        for method in METHODS:
            cells=[x for x in lib if x['suite']==suite and x['method']==method]
            sr=mean([x['sr'] for x in cells]) if all(x['complete'] for x in cells) else None
            suites.append({'suite':suite,'method':method,'tasks':len(cells),'macro_task_sr':sr,
                'successes':sum(x['successes'] for x in cells),'completed_episodes':sum(x['completed_episodes'] for x in cells),
                'expected_episodes':sum(x['expected_episodes'] for x in cells),'delta_vs_full_pp':100*(sr-baseline) if sr is not None and baseline is not None else None})
    write_csv(out/'LIBERO_SUITE_SR.csv',suites)
    write_csv(out/'UNSEEN_TASK_SR.csv',summary);write_csv(out/'PAIRED_SR_DIFFERENCES.csv',paired)
    runtime_groups=defaultdict(list)
    for plan in timings:
        runtime_groups[(plan['benchmark'],'libero90' if plan['suite']=='libero_90' else 'standard',plan['condition'],plan['method'],bool(plan['cold_model_plan']))].append(plan)
    runtime_summary=[]
    for (b,scope,condition,method,cold),plans in sorted(runtime_groups.items()):
        row={'benchmark':b,'scope':scope,'condition':condition,'method':method,'cold_model_plan':cold,'plans':len(plans)}
        for metric in ('policy_inference_ms','inference_ms','action_dit_ms','selector_ms'):
            values=sorted(float(p[metric]) for p in plans)
            row.update({metric+'_mean':mean(values),metric+'_median':statistics.median(values),
                        metric+'_p90':values[max(0,math.ceil(.9*len(values))-1)]})
        runtime_summary.append(row)
    write_csv(out/'RUNTIME_SUMMARY.csv',runtime_summary,fields=list(runtime_summary[0]) if runtime_summary else ['benchmark','scope','condition','method','cold_model_plan','plans'])
    dump(out/'SOURCE_MANIFEST.json',{**manifest,'recovery_revision':recovery,
        'trial_budget_amendment':budget,
        'trial_budget_sha256':hashlib.sha256(budget_file.read_bytes()).hexdigest() if budget else None,
        'code_sha_semantics':'code_sha identifies the frozen base; recovery_code_sha additionally identifies the isolated environment-reset recovery sources for marked LIBERO episodes.'})
    dump(out/'PROTOTYPE_MANIFEST.json',json.loads((root/'PROTOTYPE_MANIFEST.json').read_text()))
    dump(out/'PAIRING_AUDIT.json',pair_checks)
    gates={'canonical_pairing':bool(pair_checks) and all(x['verified'] for x in pair_checks)}
    for bench in ['libero','robotwin']:
        for name,file in [('preflight',root/f'runs/smoke/{bench}/preflight/PREFLIGHT_PASSED.json'),('smoke',root/f'runs/smoke/{bench}/STAGE_COMPLETE.json')]:
            valid=preflight_evidence(file,bench,manifest) if name=='preflight' else smoke_evidence(root,bench,manifest)
            gates[f'{bench}_{name}']=valid
            if not valid:issues.append(f'{bench}: {name} missing or source SHA mismatched')
    if not compat.exists():issues.append('LIBERO90 compatibility not yet determined; extension scope remains pending.')
    resume_valid=all(resume_evidence(root,b,manifest) for b in ['libero','robotwin'])
    gates['resume']=resume_valid
    if not resume_valid:issues.append('Actual smoke resume/no-overwrite verification pending.')
    complete=not issues and all(gates.values())
    dump(out/'COMPLETION.json',{'complete':complete,'episodes':len(records),'expected_episodes':sum(expected.values()),
        'complete_task_conditions':sum(x['complete'] for x in task_rows),'expected_task_conditions':len(task_rows),
        'libero90_included':extension,'gates':gates,'missing_or_unverified':issues})
    (out/'FAILURES.md').write_text('# Incomplete evaluations and controls\n\n'+('\n'.join('- '+s for s in issues) if issues else 'All planned episode counts and control gates verified.')+'\n\nPolicy failures are recorded per episode with success=false; infrastructure/missing episodes are not counted as policy failures. Worker traces are in ../attempts/.\n')
    lines=['# B_shared closed-loop SR','',f'Status: {"COMPLETE" if complete else "INCOMPLETE"}. {len(records)}/{sum(expected.values())} episodes.','',
      'Full and B_shared use eager H32/N10, E10 for LIBERO and E24 for RoboTwin. Frozen benchmark-specific prototypes are unchanged.','',
      'Unseen means absent from selector prototype calibration, not unseen by backbone training. Default LIBERO covers40 tasks; LIBERO90 is separate. RoboTwin conditions are separate.','',
      '|Benchmark/scope|Condition|Method|Successes/completed/expected|Macro task SR|ΔFull pp|','|---|---|---|---|---|---|']
    for x in summary:
        if x['partition']!='all':continue
        fmt=lambda v:'pending' if v is None else f'{v:.4f}'
        lines.append(f"|{x['benchmark']}/{x['scope']}|{x['condition']}|{x['method']}|{x['successes']}/{x['completed_episodes']}/{x['expected_episodes']}|{fmt(x['macro_task_sr'])}|{fmt(x['delta_vs_full_pp'])}|")
    lines+=['','LIBERO per-suite results:','','|Suite|Method|Successes/completed/expected|Task macro SR|ΔFull pp|','|---|---|---|---|---|']
    for x in suites:
        fmt=lambda v:'pending' if v is None else f'{v:.4f}'
        lines.append(f"|{x['suite']}|{x['method']}|{x['successes']}/{x['completed_episodes']}/{x['expected_episodes']}|{fmt(x['macro_task_sr'])}|{fmt(x['delta_vs_full_pp'])}|")
    for benchmark,condition in [('libero','standard'),('robotwin','demo_clean'),('robotwin','demo_randomized')]:
        lines+=['',f'Per-task SR: {benchmark}, {condition}','','|Suite/task|Method|Successes/completed/expected|SR|','|---|---|---|---|']
        for x in task_rows:
            if x['benchmark']!=benchmark or x['condition']!=condition:continue
            sr='pending' if x['sr'] is None else f"{x['sr']:.4f}"
            lines.append(f"|{x['suite']}/{x['task_name']}|{x['method']}|{x['successes']}/{x['completed_episodes']}/{x['expected_episodes']}|{sr}|")
    lines+=['','Per-task SR: LIBERO_SR.csv and ROBOTWIN_SR.csv. Seen/unseen/all partitions: UNSEEN_TASK_SR.csv. Paired discordances and task-group bootstrap95% intervals: PAIRED_SR_DIFFERENCES.csv. Missing cells have no completed SR.','',
       'RUNTIME_PROFILE.csv records complete policy inference (preprocess/model/postprocess), model inference, Action-DiT CUDA time and synchronized selector wall time per plan, including cold-plan labels. These are instrumented eager diagnostics; no optimized speedup claim.','',
       'Observed policy failures and rollout artifacts:']
    # Include requested statistics directly in the report, not only CSV links.
    lines+=['','Calibration-seen and selector-unseen task groups:','',
        '|Benchmark/scope|Condition|Group|Method|Successes/completed/expected|Task macro SR|ΔFull pp|',
        '|---|---|---|---|---|---|---|']
    fmt=lambda v:'pending' if v is None else f'{v:.4f}'
    for x in summary:
        if x['partition']=='all':continue
        lines.append(f"|{x['benchmark']}/{x['scope']}|{x['condition']}|{x['partition']}|{x['method']}|{x['successes']}/{x['completed_episodes']}/{x['expected_episodes']}|{fmt(x['macro_task_sr'])}|{fmt(x['delta_vs_full_pp'])}|")
    lines+=['','Verified paired outcomes (missing initialization evidence excludes a pair):','',
        '|Benchmark/scope|Condition|Group|Method|Paired episodes|Full fail / pruned success|Full success / pruned fail|Δpp|Task bootstrap 95% CI (pp)|',
        '|---|---|---|---|---|---|---|---|---|']
    for x in paired:
        lines.append(f"|{x['benchmark']}/{x['scope']}|{x['condition']}|{x['partition']}|{x['method']}|{x['paired_episodes']}|{x['full_fail_pruned_success']}|{x['full_success_pruned_fail']}|{fmt(x['delta_pp'])}|[{fmt(x['task_bootstrap95_low_pp'])}, {fmt(x['task_bootstrap95_high_pp'])}]|")
    lines+=['','Instrumented eager latency (milliseconds; mean / median / P90). Cold model plans are separated. P90 uses the nearest-rank convention. No production speedup claim.','',
        '|Benchmark/scope|Condition|Method|Cold model plan|Plans|Policy end-to-end|Model|Action-DiT|Selector|','|---|---|---|---|---|---|---|---|---|']
    for x in runtime_summary:
        cells=[' / '.join(f"{x[k+'_'+stat]:.3f}" for stat in ('mean','median','p90')) for k in ('policy_inference_ms','inference_ms','action_dit_ms','selector_ms')]
        lines.append(f"|{x['benchmark']}/{x['scope']}|{x['condition']}|{x['method']}|{x['cold_model_plan']}|{x['plans']}|"+'|'.join(cells)+'|')
    lines+=['','Observed policy failures and rollout artifacts:']
    failures=sorted((r for r,_ in records.values() if not r['success']),key=lambda r:(r['benchmark'],r['method'],str(r['task_id']),r['episode_id']))
    for row in failures[:30]:lines.append(f"- {row['benchmark']}/{row['suite']}/{row['task_name']}/{row['condition']}/{row['method']}, episode {row['episode_id']}: {row['failure_reason']}; video: {row.get('video_path',row.get('video_dir','not recorded'))}")
    lines+=['','All missing tasks and controls are explicit in COMPLETION.json and FAILURES.md. Smoke and frozen-state controls are not counted as evaluation SR.']
    if recovery:
        lines+=['','LIBERO recovery revision: completed episodes retain their original records. Resumed evaluation replays their environment initializations (without policy actions) and verifies every initial observation hash before continuing. The base code_sha is unchanged; additional recovery_code_sha identifies the isolated source revision in SOURCE_MANIFEST.json and new per-episode records.']
    if budget:
        lines+=['','User-directed trial-budget amendment: each task/condition uses episode IDs 0–19 for every method. Existing matching episodes are reused without selecting by success. Extra historical episodes are preserved outside this analysis. RoboTwin is the current execution priority; LIBERO is deferred. The original per-episode protocol_sha identifies unchanged rollout settings; TRIAL_BUDGET.json and its hash identify the revised sample count.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    source=Path(__file__).resolve().parent
    dump(out/'REPORTING_MANIFEST.json',{'runtime_code_sha':manifest['code_sha'],
        'files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob('*.py'))}})
    print(json.dumps({'complete':complete,'episodes':len(records),'expected':sum(expected.values())}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();aggregate(a.root)
