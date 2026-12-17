"""Scheduling-only recovery; preserve all model math and paired-scene admission."""
import ast
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STATIC=ROOT.parent/'global_static25_75_rollout_20261027_v1'
ORIGINAL=ROOT.parent/'global_dynamic_rollout_20261026_v1'
PRODUCER=ORIGINAL/'recovery_v3'

def replace_once(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new)

def main():
    assert not (ROOT/'MANIFEST.json').exists()
    spec=importlib.util.spec_from_file_location('static_common',STATIC/'run_common.py');common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
    counts={};pins={}
    for method in common.METHODS:
        counts[method]={}
        for task in common.read(STATIC/'PROTOCOL.json')['tasks']:
            for i in range(20):
                if common.load_episode(task,method,i):
                    p=common.episode_path(task,method,i);pins[str(p)]=common.sha(p)
                    counts[method][task]=counts[method].get(task,0)+1
    common.write(ROOT/'ADOPTION.json',dict(by_task=counts,total={m:sum(v.values()) for m,v in counts.items()},files=pins,paired_scene_video_and_budget_verified=True))
    # Generate only the missing Full arm that admits canonical scenes. No scene is
    # selected using its policy outcome, and the other original arms are not marked complete.
    source=(PRODUCER/'run_shard.py').read_text()
    source=replace_once(source,"tasks=protocol['tasks'][shard::4];job=RECOVERY/'jobs'/str(shard)",f"tasks=['put_bottles_dustbin'];job=Path({str(ROOT/'jobs/producer')!r})")
    source=replace_once(source,'for method in METHODS:',"for method in ('full_cg',):")
    source=replace_once(source,'rollouts=len(tasks)*len(METHODS)*n','rollouts=len(tasks)*n,methods=[\'full_cg\']')
    tail="    subprocess.run([sys.executable,str(RECOVERY/'analyze.py'),'--shard',str(shard)],check=True)\n    if all((ROOT/'jobs'/str(i)/'results/COMPLETE.json').exists() for i in range(4)):\n        subprocess.run([sys.executable,str(RECOVERY/'analyze.py')],check=True)\n"
    source=replace_once(source,tail,'')
    source=replace_once(source,"RECOVERY/'jobs'/str(shard)/'FAILURE.json'",f"Path({str(ROOT/'jobs/producer/FAILURE.json')!r})")
    (ROOT/'producer_run_shard.py').write_text(source)
    worker=(PRODUCER/'worker.sh').read_text()
    worker=replace_once(worker,'ROLLOUT_LOG="$ROLLOUT_ROOT/jobs/$ROLLOUT_SHARD/attempts/$ROLLOUT_ATTEMPT"',f'ROLLOUT_LOG="{ROOT}/jobs/producer/attempts/$ROLLOUT_ATTEMPT"')
    worker=replace_once(worker,'python -u "$ROLLOUT_ROOT/run_shard.py" "$ROLLOUT_SHARD"',f'python -u "{ROOT}/producer_run_shard.py" "$ROLLOUT_SHARD"')
    (ROOT/'producer_worker.sh').write_text(worker)
    source=(STATIC/'run_shard.py').read_text()
    source=replace_once(source,'if time.monotonic()-dependency_start>3600:', 'if time.monotonic()-dependency_start>10800:')
    source=replace_once(source,'            time.sleep(30)',f"            dependency=Path({str(ROOT/'jobs/global25/FAILURE.json')!r})\n            if dependency.exists() and read(dependency).get('phase')=='canonical_full':\n                raise RuntimeError('Canonical scene producer failed; inspect dependency log')\n            time.sleep(30)")
    (ROOT/'static_run_shard.py').write_text(source)
    worker=(STATIC/'worker.sh').read_text()
    worker=replace_once(worker,'ROLLOUT_LOG="$ROLLOUT_ROOT/jobs/$ROLLOUT_SHARD/attempts/$ROLLOUT_ATTEMPT"',f'ROLLOUT_LOG="{ROOT}/jobs/static_$ROLLOUT_SHARD/attempts/$ROLLOUT_ATTEMPT"')
    worker=replace_once(worker,'python -u "$ROLLOUT_ROOT/run_shard.py" "$ROLLOUT_SHARD"',f'python -u "{ROOT}/static_run_shard.py" "$ROLLOUT_SHARD"')
    (ROOT/'static_worker.sh').write_text(worker)
    submit=(ROOT.parent/'global25_resume_20261028_v1/submit.py').read_text().replace("['dustbin','global25','bsf']","['global25','global75']")
    submit=replace_once(submit,"    assert not (out/'CREATE_ATTEMPT.json').exists()", "    if name=='global25':\n        dependency=json.loads(call(['acp','jobs','describe','pt-573ysaoo','--workspace-name',p['workspace']]))\n        assert dependency['state']=='FAILED','Original scene producer must be terminal'\n    assert not (out/'CREATE_ATTEMPT.json').exists()")
    (ROOT/'submit.py').write_text(submit)
    for name,shard,parent in [('global25',0,'pt-71akfqdc'),('global75',1,'pt-rd31os81')]:
        p=common.read(STATIC/'jobs'/str(shard)/'plan.json')
        p.update(name=f'fastwam-{name}-resume-20261028-v2',parent_job=parent,
            command=f'timeout --signal=TERM --kill-after=60s 43200 /usr/bin/python3 -u {ROOT}/launch.py {name}',
            authorization='用户：Global25和Global75重提；恢复缺失公共场景是完成评测的必要前置工作',
            resume_rollouts=sum(counts[f'{name}_cg'].values()),
            dependency_strategy='Global25 first runs the original Full dustbin arm to admit20canonical scenes, then resumes fixed25. Global75 resumes concurrently; missing scenes wait<=3h with explicit producer-failure detection. Overall job<=12h.',retries=0)
        common.write(ROOT/'jobs'/name/'plan.json',p)
    common.write(ROOT/'AMENDMENT.json',dict(scope='Scheduling only: restore canonical Full scene producer inside Global25 job; preserve all accepted episodes, policy math, metrics and scene admission rules',
        producer_source=str(PRODUCER),fixed_source=str(STATIC),original_remaining_arms_not_run=['global50_cg','dynamic_005','dynamic_003'],
        inherited_dependency_failure='Previous producer worker Deleted before manifest/CUDA preflight; exact platform cause unknown',
        global25_failure='Canonical scenes unavailable after1h wait',global75_failure='Stopped after approximately12h; no Python traceback in worker tail',
        task_counts=counts))
    for p in ROOT.glob('*.py'):ast.parse(p.read_text())
    print('PREPARED', {m:sum(v.values()) for m,v in counts.items()},flush=True)

if __name__=='__main__':main()
