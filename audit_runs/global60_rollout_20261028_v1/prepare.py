"""Independent Global60 extension of the sealed paired fixed-budget evaluator."""
import ast
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'global_static25_75_rollout_20261027_v1'
PARENT=ROOT.parent/'global_dynamic_rollout_20261026_v1'
def read(p):return json.loads(p.read_text())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def replace(s,a,b):
    assert a in s,a
    return s.replace(a,b)

def main():
    assert not (ROOT/'MANIFEST.json').exists(),'Already sealed'
    p=read(OLD/'PROTOCOL.json');order=p['task_order']
    p.update(methods=['global60_cg'],comparison_methods=['full_cg','global50_cg','global60_cg'],expected_rollouts=240,shards=4,
        task_partition='Four disjoint shards of3tasks;20paired episodes/task; dustbin last in shard3',
        shard_tasks={str(i):order[i::4] for i in range(4)},fixed_budgets=[60],fixed_layer_calls={'60':138},
        budget_denominator='162 of270 eligible layer calls skipped;138 of300 calls recomputed',
        authorization='用户：再跑一个global60的12个任务的eval吧，我想看看SR',
        dependency='Read-only canonical scenes; wait<=3hours/task for missing scenes; incomplete dependency exits rather than substituting/excluding episodes',
        canonical_scene_producer='pt-5f8957fo',reuse_source=str(OLD))
    write(ROOT/'PROTOCOL.json',p)
    shutil.copyfile(OLD/'TASKS.json',ROOT/'TASKS.json')
    for name in ['sr_adapter.py','scene_state.py','admission.py']:
        shutil.copyfile(OLD/name,ROOT/name)
    sim=ROOT/'robotwin_root';(sim/'script').mkdir(parents=True,exist_ok=True)
    for path in (OLD/'robotwin_root').iterdir():
        if path.name!='script':(sim/path.name).symlink_to(path.resolve(),target_is_directory=True)
    for path in (OLD/'robotwin_root/script').iterdir():
        if path.is_file():
            if path.name=='eval_policy.py':shutil.copyfile(path,sim/'script'/path.name)
            else:(sim/'script'/path.name).symlink_to(path.resolve())
    s=(OLD/'run_common.py').read_text()
    s=replace(s,"METHODS=('global25_cg','global75_cg')","METHODS=('global60_cg',)")
    s=replace(s,"COMPARISON_METHODS=('full_cg','global50_cg','dynamic_005','dynamic_003',*METHODS)","COMPARISON_METHODS=('full_cg','global50_cg',*METHODS)")
    start=s.index('    pins={}',s.index('def verify'));end=s.index('\ndef fixed_budget',start)
    s=s[:start]+'''    manifest=read(ROOT/'MANIFEST.json');pins=dict(manifest['files'])
    for path in manifest['dependency_manifests']:
        for p,h in read(path)['files'].items():
            assert p not in pins or pins[p]==h,p
            pins[p]=h
    for p,h in pins.items():assert sha(p)==h,p
    print('MANIFEST_VERIFIED',len(pins),flush=True)
'''+s[end:]
    s=replace(s,"return {'global25_cg':25,'global75_cg':75}[method]","return 60")
    s=replace(s,'{25:68,75:203}','{60:162}')
    s=replace(s,'{25:232,75:97}','{60:138}')
    s=replace(s,'for v in (1,2)','for v in (1,2,3)')
    s=replace(s,"    return r\ndef episode_path", "    if 'admission_amendment_sha256' in r:\n        assert r['admission_amendment_sha256']==sha(PARENT/'recovery_v3/MANIFEST.json')\n        assert r['pairing_base_manifest_sha256']==sha(PARENT/'recovery_v2/MANIFEST.json')\n    return r\ndef episode_path")
    ast.parse(s);(ROOT/'run_common.py').write_text(s)
    s=(OLD/'run_shard.py').read_text()
    s=replace(s,"tasks=protocol['task_order'];job=ROOT/'jobs'/str(shard);method=METHODS[shard]","tasks=protocol['shard_tasks'][str(shard)];job=ROOT/'jobs'/str(shard);method=METHODS[0]")
    s=replace(s,'dependency_start>3600','dependency_start>10800')
    s=replace(s,'shard in range(2)','shard in range(4)')
    s=replace(s,"'--method',method","'--shard',str(shard)")
    # Claim shard completion only after its verified analysis has completed.
    start=s.index("    write(job/'COMPLETE.json'");end=s.index("\nif __name__",start)
    s=s[:start]+'''    subprocess.run([sys.executable,str(ROOT/'analyze.py'),'--shard',str(shard)],check=True)
    write(job/'COMPLETE.json',dict(manifest_sha256=sha(ROOT/'MANIFEST.json'),tasks=tasks,rollouts=len(tasks)*n,method=method))
'''+s[end:]
    ast.parse(s);(ROOT/'run_shard.py').write_text(s)
    s=(OLD/'worker.sh').read_text().replace(str(OLD),str(ROOT)).replace('0|1)','0|1|2|3)')
    (ROOT/'worker.sh').write_text(s)
    s=(OLD/'submit.py').read_text().replace('choices=(0,1)','choices=(0,1,2,3)').replace('else range(2)','else range(4)')
    s=replace(s,"    r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)\n    if r.returncode:raise RuntimeError(r.stderr[-1500:])\n    return r.stdout", "    for attempt in range(3):\n        try:\n            r=subprocess.run([SCO,'--profile','loop',*args],capture_output=True,text=True,timeout=90)\n            if r.returncode:raise RuntimeError(r.stderr[-1500:])\n            return r.stdout\n        except (RuntimeError,subprocess.TimeoutExpired):\n            if attempt==2:raise\n            print('Retrying read-only query',attempt+1,flush=True)")
    ast.parse(s);(ROOT/'submit.py').write_text(s)
    s=(OLD/'test_extension.py').read_text()
    s=replace(s,"[('global25_cg',68),('global75_cg',203)]","[('global60_cg',162)]")
    s=replace(s,"env.eval_success=b==25","env.eval_success=env.seed%2==0")
    s=replace(s,'{25:232,75:97}','{60:138}')
    s=replace(s,"successes==(2 if method=='global25_cg' else 0)","successes==1")
    s=replace(s,"r['steps']==(1 if method=='global25_cg' else 2)","r['steps']==(1 if r['scene_seed']%2==0 else 2)")
    s=replace(s,"method='global75_cg'","method='global60_cg'")
    s=s.replace('25=232 calls;75=97 calls','60=138 calls').replace('replays both methods','replays success and failure episodes')
    ast.parse(s);(ROOT/'test_extension.py').write_text(s)
    template=read(OLD/'jobs/0/plan.json')
    for shard in range(4):
        plan=dict(template,name=f'fastwam-global60-rollout-s{shard}-20261028-v1',
            command=f'timeout --signal=TERM --kill-after=60s 43200 bash {ROOT}/worker.sh {shard}',
            authorization=p['authorization'],scope='Global60 paired closed-loop SR;3tasks x20episodes;same scenes/noise/runtime as fixed25/50/75',
            tasks=p['shard_tasks'][str(shard)],method='global60_cg',canonical_scene_producer='pt-5f8957fo')
        plan.pop('parent_job',None);write(ROOT/'jobs'/str(shard)/'plan.json',plan)
    write(ROOT/'PREPARATION.json',dict(source=str(OLD),source_adapter_sha256=hashlib.sha256((OLD/'sr_adapter.py').read_bytes()).hexdigest(),
        adapter_unchanged=True,evaluator_unchanged=True,expected_rollouts=240,shards=p['shard_tasks']))
    print('PREPARED',json.dumps(p['shard_tasks']),flush=True)

if __name__=='__main__':main()
