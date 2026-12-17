"""Prepare all 120 scenes; schedule missing failures before success guards."""
import csv
import shutil
from pathlib import Path
from common import ROOT, read, write, sha

RECENT = ROOT.parent / 'first_plan_rescue_supplement_20261120_v1'
RESCUE = ROOT.parent / 'low97_rescue_20261112_v2'
STATIC = ROOT.parent / 'corrected_budget_sr_20261109_v1'


def main():
    assert not (ROOT / 'MANIFEST.json').exists()
    for name in ('sr_adapter.py', 'budget_router.py', 'scene_state.py'):
        shutil.copy2(RESCUE / name, ROOT / name)
    for name in ('runtime_env.sh', 'worker.sh', 'launch_local.py'):
        content = (RECENT / name).read_text().replace(str(RECENT), str(ROOT))
        content = content.replace('14400 bash', '86400 bash')
        (ROOT / name).write_text(content)
    script = ROOT / 'robotwin_root/script'
    script.mkdir(parents=True, exist_ok=True)
    for name in ('eval_policy.py', 'test_render.py'):
        shutil.copy2(RECENT / 'robotwin_root/script' / name, script / name)
    for name in ('assets', 'description', 'envs', 'policy', 'task_config'):
        target = ROOT / 'robotwin_root' / name
        source = (RECENT / 'robotwin_root' / name).resolve(strict=True)
        if not target.exists():
            target.symlink_to(source, target_is_directory=True)
        else:
            assert target.resolve() == source
    shutil.copy2(RECENT / 'SCHEDULES.json', ROOT / 'SCHEDULES.json')
    provenance = read(STATIC / 'results/PROVENANCE.json')['files']
    sources = {}
    for path, digest in provenance.items():
        if '/terminal_plain_b97_cg/episodes/' not in path:
            continue
        assert sha(path) == digest
        row = read(path)
        sources[(row['task'], row['pair_sha256'])] = (row, dict(path=path, sha256=digest))
    assert len(sources) == 120
    selected = read(STATIC / 'BASELINE_REUSE_AUDIT.json')['selected_scenes']
    full = {(r['task'], r['pair_sha256']): r for r in csv.DictReader(
        (ROOT.parent / 'cache_repair_rollout_20261030_v2/results/EPISODES.csv').open()) if r['method'] == 'full_cg'}
    first = {(r['task'], r['scene_key'].split(':')[1]): r for r in read(
        ROOT.parent / 'all_rescue_mechanisms_20261120_v1/ALL_INTERVENTIONS.json') if r['high_indices0'] == [0]}
    tasks = {}
    reused, all_scenes = [], []
    for s in selected:
        task, scene = s['task'], s['episode_id']
        key = (task, s['pair_sha256'])
        low, source = sources[key]
        high = s['controls']['global50_cg']
        pair = read(s['pair_path'])
        local_pair = ROOT / 'pairs' / task / f'{scene:04d}.json'
        local_pair.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s['pair_path'], local_pair)
        assert sha(local_pair) == s['pair_sha256']
        spec = dict(task=task, scene_id=scene, source_canonical_scene_id=scene, scene_seed=s['scene_seed'],
            cohort_name=f'{task}_scene{scene}', kind='window', arm='window165', name='boost_p01_n1',
            start=0, width=1, window_plan_numbers1=[1], pair_path=str(local_pair), pair_sha256=s['pair_sha256'],
            source_pair=dict(path=s['pair_path'], sha256=s['pair_sha256']),
            source_pair_manifest_sha256=pair['manifest_sha256'], source_control=source,
            source_global50=dict(path=high['path'], sha256=high['sha256']),
            source_fixed97_success=low['success'], source_global50_success=high['success'],
            source_full_success=full[key]['success'] == 'True',
            phase='success_guards' if low['success'] else 'remaining_failures')
        if key in first:
            old = first[key]
            assert old['baseline_success'] == low['success']
            spec.update(case_id=None, execution='reused', source_intervention=dict(
                path=old['intervention_path'], sha256=old['intervention_sha256']))
            reused.append(spec)
        else:
            cases = tasks.setdefault(task, [])
            spec.update(case_id=len(cases), execution='new')
            cases.append(spec)
        all_scenes.append(spec)
    assert len(reused) == 8 and sum(len(c) for c in tasks.values()) == 112
    assert sum(not s['source_fixed97_success'] for c in tasks.values() for s in c) == 10
    assert sum(s['source_fixed97_success'] for c in tasks.values() for s in c) == 102
    write(ROOT / 'CASES.json', dict(tasks=tasks, reused=reused, all_scenes=all_scenes,
        expected_new_count=112, expected_reused_count=8, expected_total_count=120))
    task_order = ['open_laptop', 'open_microwave', 'click_alarmclock', 'hanging_mug', 'put_bottles_dustbin']
    task_order += [t for t in sorted(tasks) if t not in task_order]
    write(ROOT / 'PROTOCOL.json', dict(experiment=ROOT.name, tasks=task_order,
        phases=['remaining_failures', 'success_guards'], maximum_rollouts=112, total_scenes=120,
        task_seed_starts={t: cases[0]['scene_seed'] for t, cases in tasks.items()},
        task_method_timeout_seconds=18000, phase_timeout_seconds=85000,
        policy='Every rollout uses165 at first plan,97 at all later plans',
        stopping='Run all declared cases regardless of outcomes; no replacement or window search',
        pairing='Canonical RGB/proprio/actors/instruction/setup+rollout RNG, first165 action SHA equal to paired global50',
        missing_historical_fields='Original fixed97 has no model input or stage hash; no such equality is claimed',
        observation='No additional stage observer or shadow inference',
        cohort='Original exposed 12 tasks x 10 canonical scenes; fixed rule selected after earlier exploration',
        baselines=dict(full=105, global50=108, fixed97=102, total=120),
        timing='Diagnostic serialization and simulator wall reported separately from per-plan model time; historical allocations differ'))
    for name in ('jobs', 'results', 'cache'):
        (ROOT / name).mkdir(exist_ok=True)
    print('PREPARED', len(all_scenes), 'scenes;', len(reused), 'reuse; 10 failures + 102 success guards')


if __name__ == '__main__':
    main()
