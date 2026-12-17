"""Prepare an isolated native evaluator overlay; never change prior experiments."""
import argparse
import ast
import os
from pathlib import Path
from run_common import *

def evaluator(source):
    def replace(old,new,count=1):
        nonlocal source
        assert source.count(old)==count,(old,source.count(old));source=source.replace(old,new)
    replace('    while succ_seed < test_num:\n', '''    while succ_seed < test_num:
        from sr_adapter import load_pair, load_episode, seed_scene, capture_rng, restore_rng
        previous = load_episode(task_name, os.environ['SR_METHOD'], now_id)
        if previous is not None:
            TASK_ENV.suc += int(previous['success'])
            TASK_ENV.test_num += 1
            succ_seed += 1
            now_seed = previous['scene_seed'] + 1
            now_id += 1
            continue
        paired = load_pair(now_id)
        expert_check = paired is None
        if paired is not None:
            now_seed = paired['scene_seed']
            episode_info = {'info': paired['episode_info']}
        else:
            assert now_seed - st_seed < 1000, 'Exceeded scene-admission search budget'
            seed_scene(now_seed)
''')
    replace('        try:\n            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)', '''        setup_rng = paired['setup_rng'] if paired is not None else capture_rng()
        restore_rng(setup_rng)
        try:
            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)''')
    replace('        except UnStableError as e:\n            # This seed', '''        except UnStableError as e:
            if paired is not None:
                raise RuntimeError('Canonical scene failed to initialize') from e
            # This seed''')
    # Infrastructure/program errors are fatal, never silently skipped as failed policy episodes.
    replace('                print("error occurs !")\n                continue','                raise',1)
    replace('            print("error occurs !")\n            continue','            raise',1)
    replace('        results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)\n        instruction = np.random.choice(results[0][instruction_type])', '''        if paired is None:
            results = generate_episode_descriptions(args["task_name"], episode_info_list, 100)
            instruction = str(np.random.choice(results[0][instruction_type]))
        else:
            instruction = paired['instruction']''')
    replace('        check_scene(TASK_ENV, instruction, now_seed)',
            '        check_scene(TASK_ENV, instruction, now_seed, now_id, episode_info["info"], setup_rng, paired, model)')
    ast.parse(source)
    return source

def main(episodes):
    assert not (ROOT/'MANIFEST.json').exists(),'Sealed run cannot be edited'
    mapping=read(ROOT.parent/'b_shared_closed_loop_20261011_v2/CALIBRATION_TASK_MAPPING.json')
    blocks={e['task_block'] for e in read(DYNAMIC/'COHORT.json')['episodes']}
    assert {t['dataset_task_block'] for t in mapping}==blocks and len(mapping)==12
    tasks=[t['official_task_name'] for t in mapping]
    write(ROOT/'TASKS.json',mapping)
    write(ROOT/'PROTOCOL.json',dict(tasks=tasks,methods=list(METHODS),episodes_per_task_method=episodes,
        expected_rollouts=12*4*episodes,shards=4,task_partition='task indices [shard::4]',
        condition='demo_clean',instruction_type='unseen',language_candidate_count=100,
        seed=42,scene_seed_start=4300000,max_scene_candidates_per_task=1000,
        pairing='Full expert-admitted scenes, serialized setup RNG, exact initial camera/proprio hashes and actor poses; same instruction and action noise seed42; policy outcomes never filter scenes',
        H=32,N=10,replan_steps=8,sigma_shift=5.,
        schedules=str(DYNAMIC/'SCHEDULES.json'),selector=str(DYNAMIC/'selector/SELECTOR.json'),
        selector_frozen=True,retraining=False,budgets=[0,25,40,50,60,65,70,75],
        dynamic_tolerances=[.005,.003],full_baseline='Native full action computation with Compile+CUDA Graph; no probe',
        primary_metrics=['per-task SR','macro SR','paired SR delta with task/episode bootstrap CI','actual planning latency','budget histogram','episode steps and replans'],
        timing='Steady infer_action includes probe/decision/copies, excludes preprocessing/warmup/simulation; also record rollout wall and warmup separately',
        recovery='Only complete manifest/video/pair-verified episodes skipped. Incomplete episodes replay canonical scene. Unique task shard owns all methods. No automatic retries.',
        limitations=['20 trials per task is a limited formal evaluation, not the native100-trial default' if episodes==20 else 'Finite evaluation sample',
                    'All12 tasks used for similarity calibration and predictor development; unseen instructions do not imply unseen tasks',
                    'Compiled backend differences can affect SR; Full is the deployment baseline, not expert actions']))
    sim=ROOT/'robotwin_root';old=SMOKE/'fastwam_source/third_party/RoboTwin'
    sim.mkdir(exist_ok=True);(sim/'script').mkdir(exist_ok=True)
    for name in ('assets','envs','description','policy','task_config'):
        link=sim/name
        if not link.exists():link.symlink_to(old/name,target_is_directory=True)
    (sim/'script/eval_policy.py').write_text(evaluator((old/'script/eval_policy.py').read_text()))
    # Native test_render is imported from script/ by the evaluator.
    for p in (old/'script').iterdir():
        if p.is_file() and p.name!='eval_policy.py':
            link=sim/'script'/p.name
            if not link.exists():link.symlink_to(p)
    pins={}
    for folder in ('src','configs'):
        for source in (BASE/'source'/folder).rglob('*'):
            if not source.is_file() or source.suffix not in ('.py','.yaml','.yml'):continue
            peer=SMOKE/'fastwam_source'/source.relative_to(BASE/'source')
            assert peer.exists() and sha(peer)==sha(source),f'Model/config differs from offline source: {source}'
    for manifest in (DYNAMIC/'MANIFEST.json',SMOKE/'jobs/sr/manifest.json'):
        pins[str(manifest)]=sha(manifest)
        for p,h in read(manifest)['files'].items():
            assert sha(p)==h,p;pins[p]=h
    for p in (DYNAMIC/'selector/SELECTOR.json',DYNAMIC/'selector/COMPLETE.json'):
        pins[str(p)]=sha(p)
    assets=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    for k in ('checkpoint','stats'):
        assert sha(assets[k])==assets[k+'_sha'];pins[assets[k]]=assets[k+'_sha']
    plan0=read(DYNAMIC/'jobs/test/plan.json')
    for shard in range(4):
        plan=dict(plan0,name=f'fastwam-global-dynamic-rollout-s{shard}-20261026-v1',
            command=f'timeout --signal=TERM --kill-after=60s 43200 bash {ROOT}/worker.sh {shard}',
            max_running_seconds=43200,authorization='这12个任务的提交一个正式的eval rollout',
            scope=f'Paired closed-loop SR, tasks {tasks[shard::4]},4 methods x{episodes} episodes',tasks=tasks[shard::4])
        p=ROOT/'jobs'/str(shard)/'plan.json';write(p,plan);pins[str(p)]=sha(p)
    for p in list(ROOT.glob('*.py'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.sh'))+[sim/'script/eval_policy.py']:
        pins[str(p)]=sha(p)
    write(ROOT/'MANIFEST.json',dict(files=pins))
    print('SEALED',len(pins),'files;',12*4*episodes,'rollouts',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,default=20,choices=(20,50,100))
    main(p.parse_args().episodes)
