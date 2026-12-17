"""Launch native managers; complete counts and immutable provenance gate each stage."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from ab_runtime import ROOT,atomic_json,file_hash,SPEC
BASE_ROOT=ROOT
ROOT=BASE_ROOT/'trials20'

def run(bench,stage,attempt):
    assert bench=='robotwin' and stage=='standard', 'RoboTwin is the current execution priority'
    prepared=json.loads((ROOT/'PREPARATION_PASSED.json').read_text())
    assert prepared['passed']
    for name,key in [('TRIAL_BUDGET.json','trial_budget_sha256'),('ADOPTION_MANIFEST.json','adoption_sha256'),('ORCHESTRATION_MANIFEST.json','execution_manifest_sha256')]:
        assert file_hash(ROOT/name)==prepared[key],name
    for name,h in json.loads((ROOT/'ORCHESTRATION_MANIFEST.json').read_text())['files'].items():
        assert file_hash(ROOT/name)==h,name
    source=BASE_ROOT/f'{bench}_source';output=ROOT/'runs'/stage/bench
    output.mkdir(parents=True,exist_ok=True)
    m=json.loads(Path(os.environ['AB_EXECUTION_MANIFEST']).read_text());a=m['assets'][bench]
    for path,h in m['files'].items(): assert file_hash(path)==h,path
    for p,h in [(a['checkpoint'],a['checkpoint_sha']),(a['stats'],a['stats_sha']),(a['prototype'],a['prototype_sha'])]: assert file_hash(p)==h,p
    os.environ['AB_PAIR_ROOT']=str(ROOT/'pairs'/stage)
    sys.path.insert(0,str(ROOT/'reporting'))
    from evidence import preflight_evidence,smoke_evidence,resume_evidence
    assert preflight_evidence(BASE_ROOT/'runs/smoke'/bench/'preflight/PREFLIGHT_PASSED.json',bench,m)
    assert smoke_evidence(BASE_ROOT,bench,m)
    assert resume_evidence(BASE_ROOT,bench,m)
    task='libero_uncond_2cam224_1e-4' if bench=='libero' else 'robotwin_uncond_3cam_384_release_1e-4'
    common=[f'task={task}',f'ckpt={a["checkpoint"]}',f'EVALUATION.dataset_stats_path={a["stats"]}',
        f'EVALUATION.ab_prototype_path={a["prototype"]}','seed=42','EVALUATION.action_horizon=32',
        'EVALUATION.num_inference_steps=10','EVALUATION.sigma_shift=5.0','EVALUATION.compile_action_infer=false',
        'MULTIRUN.num_gpus=1']
    if bench=='libero':
        from libero.libero import benchmark, get_libero_path
        registry=benchmark.get_benchmark_dict(); inventory={}
        for suite in ('libero_spatial','libero_object','libero_goal','libero_10','libero_90'):
            ts=registry[suite]();inventory[suite]={'tasks':ts.n_tasks,'assets':[]}
            for i in range(ts.n_tasks):
                t=ts.get_task(i)
                for kind,name in [('bddl_files',t.bddl_file),('init_states',t.init_states_file)]:
                    p=Path(get_libero_path(kind))/t.problem_folder/name
                    assert p.is_file(),p
                    inventory[suite]['assets'].append({'path':str(p),'sha256':file_hash(p)})
        assert [inventory[s]['tasks'] for s in inventory]==[10,10,10,10,90]
        atomic_json(output/'LIBERO_COMPATIBILITY.json',inventory)
        smoke_tasks=ROOT/'libero_smoke_tasks.csv'
        suitearg='[libero_90]' if stage=='libero90' else '[libero_spatial,libero_object,libero_goal,libero_10]'
        common+=['EVALUATION.replan_steps=10','EVALUATION.num_steps_wait=30',
            'EVALUATION.binarize_gripper=true','EVALUATION.use_action_ensembler=false',
            'EVALUATION.visualize_future_video=false',f'EVALUATION.num_trials={1 if stage=="smoke" else 50}',
            f'MULTIRUN.task_suite_names={suitearg}']
        if stage=='smoke':common.append(f'MULTIRUN.task_file={smoke_tasks}')
        expected=3 if stage=='smoke' else (4500 if stage=='libero90' else 2000)
        task_overrides=[[]]
    else:
        import yaml
        native=yaml.safe_load((source/'third_party/RoboTwin/task_config/_eval_step_limit.yml').read_text())
        assert len(native)==50
        atomic_json(output/'TASK_LIST.json',list(native))
        common+=['EVALUATION.replan_steps=24','MULTIRUN.max_tasks_per_gpu=1',
            f'EVALUATION.robotwin_root={source}/third_party/RoboTwin',
            f'EVALUATION.eval_num_episodes={1 if stage=="smoke" else 20}',
            'EVALUATION.instruction_type=unseen']
        task_overrides=[[f'EVALUATION.task_name={task}'] for task in ('adjust_bottle','click_bell')] if stage=='smoke' else [[]]
        expected=4 if stage=='smoke' else 2000
    for method,keep in [('Full',None),('B_shared_50',SPEC[bench][2][0]),('B_shared_25',SPEC[bench][2][1])]:
        method_out=output/method;method_out.mkdir(exist_ok=True)
        for extra in task_overrides:
            cmd=[sys.executable,str(source/f'experiments/{bench}/run_{bench}_manager.py'),*common,
                 f'EVALUATION.output_dir={method_out}',f'EVALUATION.ab_mode={"full" if keep is None else "B_shared"}',
                 f'EVALUATION.ab_keep={"null" if keep is None else keep}',*extra]
            print('Launching',cmd,flush=True)
            subprocess.run(cmd,check=True,cwd=source)
        rows=[json.loads(p.read_text()) for p in method_out.rglob('*.json') if p.parent.name in ('standard','demo_clean','demo_randomized') and p.stem.isdigit()]
        assert len(rows)==expected,(method,len(rows),expected)
        assert all(x['code_sha']==m['code_sha'] and x['method']==method for x in rows)
        atomic_json(method_out/'METHOD_COMPLETE.json',{'method':method,'episodes':expected,'code_sha':m['code_sha']})
    atomic_json(output/'STAGE_COMPLETE.json',{'stage':stage,'benchmark':bench,'episodes_per_method':expected,'code_sha':m['code_sha'],'methods':['Full','B_shared_50','B_shared_25']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('benchmark',choices=['libero','robotwin']);p.add_argument('stage',choices=['smoke','standard','libero90']);p.add_argument('attempt')
    args=p.parse_args();run(args.benchmark,args.stage,args.attempt)
