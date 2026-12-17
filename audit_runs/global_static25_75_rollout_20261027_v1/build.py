"""Prepare an independent extension; all previous experiment sources stay sealed."""
import ast
import shutil
from run_common import *

def replace(s,a,b,count=1):
    assert s.count(a)==count,(a,s.count(a))
    return s.replace(a,b)

def main():
    assert not (ROOT/'MANIFEST.json').exists(),'Already sealed'
    old=PARENT/'recovery_v2'
    p=read(PARENT/'PROTOCOL.json')
    p.update(methods=list(METHODS),comparison_methods=list(COMPARISON_METHODS),expected_rollouts=480,
        shards=2,task_partition='One fixed budget per worker; all12 tasks,20 episodes each',
        task_order=[t for t in p['tasks'] if t not in ('open_laptop','put_bottles_dustbin')]+['open_laptop','put_bottles_dustbin'],
        parent=str(PARENT),parent_manifest_sha256=sha(PARENT/'MANIFEST.json'),
        dependency='Read-only canonical Full pairs; pending tasks last; wait at most3600s per task for all20 scenes, otherwise exit incomplete',
        fixed_budgets=[25,75],fixed_layer_calls={'25':232,'75':97},
        budget_denominator='270 eligible calls after30 mandatory first-step layers; mask skip counts68/203',
        execution='Monolithic Compile+CUDA Graph fixed mask; no online probe or predictor; same fresh video prefill as Global50',
        recovery='Verified per-episode continuation within this extension; canonical scenes always read from parent; zero automatic retries')
    write(ROOT/'PROTOCOL.json',p)
    shutil.copyfile(PARENT/'TASKS.json',ROOT/'TASKS.json')
    for name in ('scene_state.py','admission.py'):
        shutil.copyfile(old/name,ROOT/name)
    sim=ROOT/'robotwin_root';(sim/'script').mkdir(parents=True,exist_ok=True)
    for path in (old/'robotwin_root').iterdir():
        if path.name!='script':(sim/path.name).symlink_to(path.resolve(),target_is_directory=True)
    for path in (old/'robotwin_root/script').iterdir():
        if path.is_file():
            if path.name=='eval_policy.py':shutil.copyfile(path,sim/'script'/path.name)
            else:(sim/'script'/path.name).symlink_to(path.resolve())
    s=(old/'sr_adapter.py').read_text()
    s=replace(s,'ROOT,RECOVERY,DYNAMIC,BASE,read,write,sha,episode_path,load_episode',
        'ROOT,PARENT,DYNAMIC,BASE,read,write,sha,episode_path,load_episode,pair_path,canonical_pair,fixed_budget,fixed_schedule')
    start=s.index('def load_pair(index):');end=s.index('\ndef check_scene',start)
    s=s[:start]+"def load_pair(index):\n    return canonical_pair(os.environ['SR_TASK'],index)\n"+s[end:]
    start=s.index("    p=ROOT/'pairs'",s.index('def check_scene'))
    end=s.index('    model._sr_episode',start)
    s=s[:start]+'''    assert existing is not None,'Fixed baselines require canonical scenes'
    assert existing['hashes']==hashes,'Initial observation mismatch'
    assert existing['actors']==actors,'Initial actor pose mismatch'
    assert existing['instruction']==instruction and existing['scene_seed']==seed
    restore_rng(existing['rollout_rng'])
'''+s[end:]
    s=replace(s,"pair=ROOT/'pairs'/task/f'{i:04d}.json'","pair=pair_path(task,i)")
    s=replace(s,"recovery_manifest_sha256=sha(RECOVERY/'MANIFEST.json')","parent_manifest_sha256=sha(PARENT/'MANIFEST.json')")
    s=replace(s,'    from online_runtime import OnlineRouter\n    from risk_selector import Selector\n','')
    start=s.index("    dynamic=method.startswith");end=s.index('    infer=adapt_infer',start)
    s=s[:start]+'''    budget=fixed_budget(method)
    loop=GraphLoop(ActionLoop(model,mask=fixed_schedule(method,plans),compiled=True))
'''+s[end:]
    s=replace(s,"selector_sha256=sha(DYNAMIC/'selector/SELECTOR.json'),","fixed_budget=budget,mask_sha256=hashlib.sha256(__import__('json').dumps(plans[str(budget)]['mask']).encode()).hexdigest(),")
    s=replace(s,'includes online probe/decision/graph copies','includes graph copies; fixed budget has no online probe/decision')
    start=s.index('            if dynamic:');end=s.index('            video.graph.allow_capture',start)
    s=s[:start]+'''            a=infer(*args,**kwargs)['action'].clone()
            assert torch.isfinite(a).all() and torch.equal(a,infer(*args,**kwargs)['action'])
            loop.allow_capture=False
'''+s[end:]
    s=replace(s,"b=int(loop.last_budget) if dynamic else (50 if method=='global50_cg' else 0)",'b=budget')
    start=s.index('        if dynamic:');end=s.index('        policy._sr_plans.append',start)
    s=s[:start]+s[end:]
    ast.parse(s);(ROOT/'sr_adapter.py').write_text(s)
    s=(old/'run_shard.py').read_text()
    s=replace(s,"tasks=protocol['tasks'][shard::4];job=RECOVERY/'jobs'/str(shard)","tasks=protocol['task_order'];job=ROOT/'jobs'/str(shard);method=METHODS[shard]")
    s=replace(s,'        for method in METHODS:', '''        dependency_start=time.monotonic()
        while not all(pair_path(task,i).exists() for i in range(n)):
            missing=[i for i in range(n) if not pair_path(task,i).exists()]
            write(job/'PROGRESS.json',dict(task=task,method=method,state='WAITING_FOR_CANONICAL_SCENES',missing=missing))
            print('WAITING_FOR_CANONICAL_SCENES',task,missing,flush=True)
            if time.monotonic()-dependency_start>3600:
                raise TimeoutError(f'Canonical scene dependency unresolved for {task}; no episodes replaced or excluded')
            time.sleep(30)
        for i in range(n):canonical_pair(task,i)
        for method in (method,):''')
    s=s.replace("RECOVERY/'robotwin_root'","ROOT/'robotwin_root'")
    s=replace(s,'rollouts=len(tasks)*len(METHODS)*n','rollouts=len(tasks)*n,method=method')
    start=s.index('    subprocess.run([sys.executable,str(RECOVERY');end=s.index("\nif __name__",start)
    s=s[:start]+'''    subprocess.run([sys.executable,str(ROOT/'analyze.py'),'--method',method],check=True)
'''+s[end:]
    s=s.replace('shard in range(4)','shard in range(2)').replace("RECOVERY/'jobs'","ROOT/'jobs'")
    ast.parse(s);(ROOT/'run_shard.py').write_text(s)
    s=(old/'worker.sh').read_text().replace(str(old),str(ROOT)).replace('0|1|2|3','0|1')
    (ROOT/'worker.sh').write_text(s)
    s=(old/'submit.py').read_text().replace('RECOVERY as ROOT','ROOT')
    start=s.index('    parent=json.loads(');end=s.index('    assert not (out/',start)
    s=s[:start]+s[end:]
    s=s.replace("    verify();out=", "    out=")
    # Full pinned-source verification runs once for the two submissions together.
    start=s.index("if __name__=='__main__':")
    s=s[:start]+'''if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,choices=(0,1));a=p.parse_args()
    verify()
    for shard in ([a.shard] if a.shard is not None else range(2)):main(shard)
'''
    ast.parse(s);(ROOT/'submit.py').write_text(s)
    # Keep identical paired bootstrap and SR definitions; add the two fixed arms.
    s=(old/'analyze.py').read_text().replace('for m in METHODS:', 'for m in COMPARISON_METHODS:')
    s=s.replace("('dynamic_005','dynamic_003')", "('dynamic_005','dynamic_003','global25_cg','global75_cg')")
    s=s.replace("recovery_manifest_sha256=sha(RECOVERY/'MANIFEST.json')", "parent_manifest_sha256=sha(PARENT/'MANIFEST.json')")
    s=s.replace('× 4种方法','× 6种方法')
    start=s.index("if __name__=='__main__':")
    s=s[:start]+'''def summarize_method(method):
    protocol=read(ROOT/'PROTOCOL.json');n=protocol['episodes_per_task_method']
    rows=[load_episode(t,method,i) for t in protocol['tasks'] for i in range(n)]
    assert all(rows)
    write(ROOT/'results'/method/'RESULTS.json',dict(complete=True,method=method,episodes=len(rows),
        successes=sum(r['success'] for r in rows),sr=float(np.mean([r['success'] for r in rows])),
        mean_model_wall_ms=float(np.mean([v['wall_ms'] for r in rows for v in r['plans']])),
        manifest_sha256=sha(ROOT/'MANIFEST.json'),paired_scenes_verified=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS);a=p.parse_args()
    if a.method:summarize_method(a.method)
    else:analyze(read(ROOT/'PROTOCOL.json')['tasks'],ROOT/'results/comparison')
'''
    ast.parse(s);(ROOT/'analyze.py').write_text(s)
    plan0=read(old/'jobs/2/plan.json')
    for shard,method in enumerate(METHODS):
        plan=dict(plan0,name=f'fastwam-{method.replace("_", "-")}-rollout-20261027-v1',
            command=f'timeout --signal=TERM --kill-after=60s 43200 bash {ROOT}/worker.sh {shard}',
            authorization='ok，你把global 25和global 75都提上',scope=f'{method}:12tasks x20paired episodes; fixed global ACS mask',
            tasks=p['tasks'],method=method,canonical_scene_producer='pt-xnhexh6y')
        plan.pop('parent_job',None);write(ROOT/'jobs'/str(shard)/'plan.json',plan)
    print('PREPARED 480 paired rollouts; fixed Global25/75')

if __name__=='__main__':main()
