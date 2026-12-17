"""Prepare the finite 120-episode, frozen weighted138 paired SR screen."""
import shutil
from run_common import ROOT, HISTORICAL, PARENT, SCHEDULE_SOURCE, METHODS, COMPARISON_METHODS, read, write, sha, schedule_record


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    previous = read(HISTORICAL / 'PROTOCOL.json')
    tasks = previous['tasks']
    # Fixed round-robin over the prespecified task list. Never select by outcome.
    shard_tasks = {str(i): tasks[i::3] for i in range(3)}
    protocol = dict(
        tasks=tasks, methods=list(METHODS), comparison_methods=list(COMPARISON_METHODS),
        episodes_per_task_method=10, episode_ids=list(range(10)), expected_rollouts=120,
        reused_control_records=240, shards=3, shard_tasks=shard_tasks,
        condition='demo_clean', instruction_type='unseen', seed=42, H=32, N=10,
        replan_steps=8, sigma_shift=5., action_calls=138,
        authorization='User: 去做 — proceed with strict-budget verification and small paired SR for weighted138.',
        selection='Canonical IDs0..9 in each of the same12 explicit simulator tasks, independent of outcomes. No task or scene replacement.',
        candidate='qfixed_weighted_b138', candidate_source=str(SCHEDULE_SOURCE),
        candidate_source_sha256=sha(SCHEDULE_SOURCE), candidate_mask_sha256=schedule_record(METHODS[0])['mask_sha256'],
        candidate_motivation='Frozen previously computed schedule; selected for SR following two offline screens. No mask search or predictor fitting in this SR run.',
        pairing='Historical canonical expert-admitted scenes; exact camera/proprio/actor hashes, instruction and rollout RNG checked before scoring.',
        baseline_reuse='Read-only, hash-audited existing exchange1_cg and global50_cg on exactly the same120 canonical scenes. No duplicate baseline writer.',
        primary_comparator='exchange1_cg', secondary_comparator='global50_cg',
        execution='Same frozen Compile+CUDA Graph policy runtime, BF16 residual cache, fresh video prefill per planning call.',
        gpu_preflight='Pilot first checks weighted138 on adjust_bottle/0 and open_laptop/0; no scored action in preflight. Exact repeatability, actual calls, backend tolerance and native success-state restoration are checked.',
        release='Shards1/2 may be submitted only after hash-verified GPU preflight COMPLETE. No job stop or automatic GPU retry.',
        task_method_timeout_seconds=7200, max_running_seconds=21600, automatic_platform_retries=0,
        max_gpu_workers=3, cpu_per_worker=8, memory_gib_per_worker=128,
        metrics=['per-task and macro SR', 'paired candidate-only/comparator-only successes',
                 'task-then-paired-episode bootstrap interval', 'actual layer calls', 'descriptive planning timing'],
        timing='Historical allocations and trajectories differ; observed planning times are not a controlled same-GPU speedup.',
        missing='Missing or failed runs remain missing; never imputed as task failure or replaced by a different scene.',
        limitations=['Small exploratory screen on previously evaluated tasks and scenes; not a fresh blind test.',
                     'Ten episodes per task have limited power for small SR differences.',
                     'RMSE improvements do not imply SR improvement; no dynamic policy is evaluated in these rollouts.'])
    write(ROOT / 'PROTOCOL.json', protocol)
    for name in ('TASKS.json', 'scene_state.py', 'admission.py'):
        shutil.copyfile(HISTORICAL / name, ROOT / name)
    simulator = ROOT / 'robotwin_root'
    (simulator / 'script').mkdir(parents=True, exist_ok=True)
    for path in (HISTORICAL / 'robotwin_root').iterdir():
        target = simulator / path.name
        if path.name != 'script' and not target.exists():
            target.symlink_to(path.resolve(), target_is_directory=path.is_dir())
    for path in (HISTORICAL / 'robotwin_root/script').iterdir():
        target = simulator / 'script' / path.name
        if path.name == 'eval_policy.py':
            shutil.copyfile(path, target)
        elif not target.exists():
            target.symlink_to(path.resolve(), target_is_directory=path.is_dir())
    pairs = {}
    for task in tasks:
        for index in range(10):
            path = PARENT / 'pairs' / task / f'{index:04d}.json'
            row = read(path)
            assert row['episode_id'] == index and row['manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
            pairs[str(path)] = sha(path)
    write(ROOT / 'CANONICAL_SCENES.json', dict(files=pairs, count=120, outcome_filtering=False))
    write(ROOT / 'SCHEDULES.json', dict(arms=[schedule_record(METHODS[0])], source=str(SCHEDULE_SOURCE), source_sha256=sha(SCHEDULE_SOURCE)))
    template = read(ROOT.parent / 'dynamic_budget_value_20261103_v1/jobs/plan.json')
    for shard in range(3):
        plan = dict(template, name=f'fastwam-weighted138-sr-s{shard}-20261104-v1',
                    command=f'timeout --signal=TERM --kill-after=60s 21600 bash {ROOT}/worker.sh {shard}',
                    max_running_seconds=21600, retries=0, tasks=shard_tasks[str(shard)],
                    methods=list(METHODS), episodes=40, authorization=protocol['authorization'],
                    scope='Frozen weighted138 SR on four tasks x10 fixed paired episodes. Pilot preflight precedes scoring; other two shards gated by its receipt.')
        write(ROOT / 'jobs' / str(shard) / 'plan.json', plan)
    shutil.copyfile(ROOT.parent / 'dynamic_budget_value_20261103_v1/jobs/job_verified.json', ROOT / 'jobs/RESOURCE_TEMPLATE.json')
    write(ROOT / 'PREPARATION.json', dict(new_rollouts=120, reused_control_records=240, canonical_scenes=120,
        evaluator_unchanged=sha(simulator / 'script/eval_policy.py') == sha(HISTORICAL / 'robotwin_root/script/eval_policy.py'),
        no_refit=True, source_schedule_sha256=sha(SCHEDULE_SOURCE)))
    print('PREPARED 120 NEW WEIGHTED138 ROLLOUTS, 240 REUSED CONTROLS', flush=True)


if __name__ == '__main__':
    main()
