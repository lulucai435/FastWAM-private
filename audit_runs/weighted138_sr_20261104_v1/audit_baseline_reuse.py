"""Read-only provenance audit of historical paired SR controls (stdlib only).

Select canonical scenes by increasing seed before reading any outcome. This
does not inspect the new weighted candidate or modify historical experiments.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
OLD = ROOT.parent / 'cache_repair_rollout_20261030_v2'
PARENT = ROOT.parent / 'global_dynamic_rollout_20261026_v1'


def read(path):
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=None)
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def summary(values):
    ordered = sorted(values)
    def quantile(q):
        position = (len(ordered)-1)*q
        low = int(position)
        return ordered[low] + (ordered[min(low+1,len(ordered)-1)]-ordered[low])*(position-low)
    return dict(count=len(values), total=sum(values), mean=statistics.mean(values),
                median=statistics.median(values), p95=quantile(.95), minimum=min(values), maximum=max(values))


def main():
    destination = ROOT / 'BASELINE_REUSE_AUDIT.json'
    assert not destination.exists(), 'Do not overwrite an existing audit'
    assert not (ROOT / 'MANIFEST.json').exists(), 'New experiment is already sealed'
    protocol = read(OLD / 'PROTOCOL.json')
    tasks = protocol['tasks']
    assert len(tasks) == 12 and protocol['episodes_per_task_method'] == 20
    source_pins = {}
    def pin(path, expected=None):
        # Preserve lexical paths because old manifests may pin symlink paths.
        path = str(Path(path).absolute())
        digest = sha(path)
        if expected is not None:
            assert digest == expected, path
        assert path not in source_pins or source_pins[path] == digest
        source_pins[path] = digest
        return digest

    pin(__file__)
    pin(OLD / 'MANIFEST.json')
    pin(PARENT / 'MANIFEST.json')
    canonical_index = read(OLD / 'CANONICAL_SCENES.json')
    selected = []
    # Freeze the selection before any historical success value is opened.
    for task in tasks:
        pairs = []
        for index in range(20):
            path = PARENT / 'pairs' / task / f'{index:04d}.json'
            pair = read(path)
            digest = pin(path, canonical_index['files'][str(path)])
            assert pair['episode_id'] == index
            assert pair['manifest_sha256'] == sha(str(PARENT / 'MANIFEST.json'))
            assert set(pair['hashes']) == {'head_camera','left_camera','right_camera','proprio'}
            assert pair['instruction'] and pair['actors'] and pair['setup_rng'] and pair['rollout_rng']
            pairs.append((pair['scene_seed'], index, path, digest, pair))
        pairs.sort(key=lambda x:(x[0], x[1]))
        assert [x[1] for x in pairs] == list(range(20)), task
        assert len({x[0] for x in pairs}) == 20
        for seed,index,path,digest,pair in pairs[:10]:
            selected.append(dict(task=task, episode_id=index, scene_seed=seed,
                pair_path=str(path), pair_sha256=digest, instruction=pair['instruction'],
                initial_observation_sha256=pair['hashes'],
                actors_sha256=hashlib.sha256(json.dumps(pair['actors'],sort_keys=True).encode()).hexdigest(),
                setup_rng_present=True, rollout_rng_present=True, controls={}))
    assert len(selected) == 120
    print('SELECTION_FROZEN_120_SCENES', flush=True)

    manifest = read(OLD / 'MANIFEST.json')
    # Full current-byte verification includes the 12 GB checkpoint, simulator,
    # policy/ACS source, calibration schedules, frozen dependencies and scenes.
    for number,(path,digest) in enumerate(manifest['files'].items()):
        pin(path,digest)
        if number % 500 == 0:
            print('MANIFEST_FILES_VERIFIED',number,flush=True)
    parent_manifest = read(PARENT / 'MANIFEST.json')
    assert all(manifest['files'].get(k) == v for k,v in parent_manifest['files'].items())
    print('ALL_FROZEN_SOURCE_AND_MODEL_FILES_VERIFIED',len(manifest['files']),flush=True)

    spec = importlib.util.spec_from_file_location('_old_reuse_common', OLD/'run_common.py')
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    common.sha = lambda path: pin(path)
    selected_by_key = {(r['task'],r['episode_id']):r for r in selected}
    all_rows = {}
    config_comparisons = []
    selected_timings = {}
    completion_files = []
    runtime_profiles = []
    for method in ('exchange1_cg','global50_cg','restore1_cg'):
        rows = []
        method_root = common.method_root(method)
        for task in tasks:
            folder = method_root/'runs'/task/method
            complete_path = folder/'COMPLETE.json'
            complete = read(complete_path)
            pin(complete_path)
            assert complete['episodes'] == 20
            assert complete['manifest_sha256'] == sha(str(method_root/'MANIFEST.json'))
            assert len(complete['records']) == 20
            completion_files.append(str(complete_path))
            task_rows = []
            config_path = folder/'config.json'
            config = read(config_path)
            pin(config_path)
            assert config['task_name'] == task and config['seed'] == 42
            for index in range(20):
                # Existing frozen loader checks manifest, actual plan count,
                # success type, scene/video hashes, warmup gates and runtime.
                row = common.load_episode(task,method,index)
                assert row is not None
                path = common.episode_path(task,method,index)
                digest = pin(path,complete['records'][str(path)])
                assert row['steps'] <= row['step_limit']
                assert row['failure_reason'] == ('' if row['success'] else 'native_step_limit')
                if not row['success']:
                    assert row['steps'] == row['step_limit'], (task,method,index)
                expected_calls = 165 if method == 'global50_cg' else (138 if method=='exchange1_cg' else 139)
                assert all(p['layer_calls']==expected_calls for p in row['plans'])
                if method=='global50_cg':
                    assert all(p['budget']==50 for p in row['plans'])
                if task=='open_laptop':
                    assert row['scene_state_restoration']['arm_tag'] in ('left','right')
                rows.append(row)
                task_rows.append(row)
                if index<10 and method!='restore1_cg':
                    item=selected_by_key[task,index]
                    assert (row['scene_seed'],row['pair_sha256']) == (item['scene_seed'],item['pair_sha256'])
                    item['controls'][method]=dict(path=str(path),sha256=digest,success=row['success'],
                        steps=row['steps'],step_limit=row['step_limit'],replans=row['replans'],
                        rollout_wall_s=row['rollout_wall_s'],config_path=str(config_path),config_sha256=sha(str(config_path)),
                        manifest_sha256=row['manifest_sha256'],
                        video_path=row['video_path'],video_sha256=row['video_sha256'],
                        recovery_manifest_sha256=row.get('recovery_manifest_sha256'),
                        runtime_files=row.get('runtime_files',{}))
            assert sum(x['success'] for x in task_rows)==complete['successes']
            print('TASK_METHOD_VERIFIED',task,method,20,flush=True)
            if method=='global50_cg':
                runtime_path=folder/'RUNTIME.json'
                runtime=read(runtime_path)
                pin(runtime_path)
                assert runtime['method']==method and runtime['cudnn']==90701
                runtime_profiles.append(dict(path=str(runtime_path),**runtime,
                    linkage='Task-level runtime receipt; older G50 episode rows do not bind a runtime-file hash per episode'))
            else:
                runtime_paths={p for row in task_rows for p in row['runtime_files']}
                for runtime_path in sorted(runtime_paths):
                    runtime=read(runtime_path)
                    assert runtime['cudnn']==90701 and runtime['method']==method
                    runtime_profiles.append(dict(path=runtime_path,**runtime,linkage='Episode-hash-bound runtime'))
        all_rows[method]=rows

    for task in tasks:
        paths=[common.method_root(m)/'runs'/task/m/'config.json' for m in ('exchange1_cg','global50_cg')]
        configs=[read(p) for p in paths]
        ignored={'eval_output_dir'}
        normalized=[{k:v for k,v in c.items() if k not in ignored} for c in configs]
        assert normalized[0]==normalized[1], task
        config_comparisons.append(dict(task=task,identical_except=sorted(ignored),shared=normalized[0],paths=list(map(str,paths))))
        for index in range(10):
            controls=selected_by_key[task,index]['controls']
            assert len(controls)==2
            assert controls['exchange1_cg']['step_limit']==controls['global50_cg']['step_limit']

    # Pair/admission patches changed setup handling, not the native scored loop.
    def scored_loop(path):
        text=Path(path).read_text()
        start=text.index('        succ = False\n')
        end=text.index('        now_id += 1\n',start)
        return text[start:end]
    evaluator_paths=[OLD/'robotwin_root/script/eval_policy.py',PARENT/'robotwin_root/script/eval_policy.py']
    evaluator_paths += [PARENT/f'recovery_v{i}/robotwin_root/script/eval_policy.py' for i in (1,2,3)]
    assert all(p.exists() for p in evaluator_paths)
    loops=[scored_loop(p) for p in evaluator_paths]
    assert all(x==loops[0] for x in loops), 'Native scored action/success loop changed'
    for path in evaluator_paths:
        pin(path)
    simulator_root=REPO/'audit_runs/next_wam_20261022_v1/fastwam_source/third_party/RoboTwin'
    for root in (OLD,PARENT):
        assert (root/'robotwin_root/envs').resolve()==simulator_root/'envs'
        assert (root/'robotwin_root/task_config').resolve()==simulator_root/'task_config'
    for task in tasks:
        assert str(simulator_root/'envs'/f'{task}.py') in manifest['files']

    for method in ('exchange1_cg','global50_cg'):
        subset=[r for r in all_rows[method] if r['episode_id']<10]
        per_task=[]
        for task in tasks:
            a=[r for r in subset if r['task']==task]
            per_task.append(dict(task=task,rollout_wall_s=summary([r['rollout_wall_s'] for r in a]),
                warmup_total_s=sum(p['warmup_ms'] for r in a for p in r['plans'])/1000,
                steps_total=sum(r['steps'] for r in a)))
        selected_timings[method]=dict(rollout_wall_s=summary([r['rollout_wall_s'] for r in subset]),
            warmup_total_s=sum(p['warmup_ms'] for r in subset for p in r['plans'])/1000,
            per_task=per_task)
    fixed_shards=[]
    for shard in range(3):
        shard_tasks=tasks[shard::3]
        walls=[x['rollout_wall_s']['total'] for x in selected_timings['exchange1_cg']['per_task'] if x['task'] in shard_tasks]
        fixed_shards.append(dict(shard=shard,tasks=shard_tasks,historical_exchange1_rollout_s=sum(walls)))

    result=dict(passed=True,baseline_reuse_supported=True,scope='Historical paired SR controls for120 prespecified scenes; new candidate has not been inspected or run by this audit',
        selection=dict(tasks=tasks,episodes_per_task=10,total_scenes=120,
            rule='Within each task sort canonical scenes by(scene_seed,episode_id), take first10 before reading outcomes; verified these are IDs0..9',
            outcomes_used_for_selection=False,new_candidate_outcomes_inspected=False),
        verified_full_history={m:dict(episodes=len(rows),successes=sum(r['success'] for r in rows),
            task_count=len({r['task'] for r in rows}),per_task_episodes=20) for m,rows in all_rows.items()},
        selected_control_summary={m:dict(episodes=120,successes=sum(r['controls'][m]['success'] for r in selected)) for m in ('exchange1_cg','global50_cg')},
        selected_scenes=selected,config_comparisons=config_comparisons,
        completion_files=completion_files,runtime_profiles=runtime_profiles,
        source_verification=dict(all2547_frozen_files_verified=len(manifest['files'])==2547,
            repair_manifest_files=len(manifest['files']),parent_manifest_files=len(parent_manifest['files']),
            parent_hashes_identically_included=True,checkpoint_rehashed=True,
            scored_native_loop_identical=True,scored_loop_sha256=hashlib.sha256(loops[0].encode()).hexdigest(),
            evaluator_paths=list(map(str,evaluator_paths)),simulator_source=str(simulator_root)),
        required_candidate_compatibility=[
            'Use exactly selected pair_path/pair_sha256, task_name, episode_id andscene_seed; do not regenerate or replace failed scenes.',
            'Restore canonical setup_rng androllout_rng; use exact stored instruction; assert all3 initialcamera/proprio byte hashes andactor poses.',
            'Same frozen model checkpoint, normalizer, policy/simulator source andtask configs; config changes limited to output/episode count/method mask.',
            'Maintain seed42 CPU action noise, BF16,H32,N10,replan8,sigma_shift5,text_cfg1; freshvideo prefill andper-chunk action cache reset.',
            'Preserve native open_laptop arm_tag restoration andnative eval_success/step-limit criterion; save only completed episodes with video/plan/provenance hashes.',
            'Validate weightedmask actual138calls, eager-vs-compiled consistency anddeterministic graph replay before scored actions; do not change prior control records.',
            'Use original pinned runtime dependencies andH100/cuDNN90701 compatibility; audit any source/backend deviations explicitly before treating historical SR as strict controls.'
        ],
        timing=dict(selected=selected_timings,three_round_robin_shards=fixed_shards,
            one_gpu_planning_range_hours=[6,8],three_gpu_elapsed_planning_range_hours=[2,3],
            basis='Historical120-episode rollout walls about4.8–4.9hours already include promptwarmup, preprocessing, simulation andvideo; exclude task subprocess/model initialization andsome setup overhead. Ranges are planning estimates, not guarantees.',
            caveat='Different GPU allocations andpolicy trajectories; historical wall/planning times cannot establish controlled new-method speedup.'),
        limitations=[
            'These12 tasks/canonical scenes were already explored; this is a paired developmental SR check, not fresh blind validation orunseen-task evidence.',
            'Prior G50 episodes bind scene/video/source manifests but lack per-episode runtime receipt hashes; task-level latest runtime receipts andpinned worker code provide weaker hardware-version attribution.',
            'Source hashes cannot reconstruct historical hidden process state; strict scene replay relies on recorded manifests andthe runtime assertions that gated episode recording.',
            '120 episodes provide a small sample; report paired task/episode uncertainty anddo not infer noninferiority merely from anonsignificant difference.'
        ],source_pins=source_pins)
    destination.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('BASELINE_REUSE_AUDIT_COMPLETE',len(source_pins),sha(str(destination)),flush=True)


if __name__=='__main__':
    main()
