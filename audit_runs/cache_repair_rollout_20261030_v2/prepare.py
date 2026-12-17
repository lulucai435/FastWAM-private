"""Prepare paired closed-loop evaluation of two frozen cache repairs."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'global60_rollout_20261028_v1'
PARENT = ROOT.parent / 'global_dynamic_rollout_20261026_v1'
CLIFF = ROOT.parent / 'cache_cliff_20261029_v1'
PREVIOUS = ROOT.parent / 'cache_repair_rollout_20261029_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    resume = read(ROOT / 'RECOVERY_INVENTORY.json')
    remaining = len(resume['baselines']['global60_cg']['missing_episode_ids'])
    protocol = read(OLD / 'PROTOCOL.json')
    for field in ('selector', 'selector_frozen', 'budgets', 'dynamic_tolerances', 'fixed_budgets',
                  'fixed_layer_calls', 'canonical_scene_producer', 'reuse_source'):
        protocol.pop(field, None)
    protocol.update(
        methods=['restore1_cg', 'exchange1_cg'],
        comparison_methods=['full_cg', 'global50_cg', 'global60_cg', 'restore1_cg', 'exchange1_cg'],
        expected_rollouts=480, required_baseline_continuation=remaining,
        baseline_continuation=dict(task='put_bottles_dustbin', method='global60_cg', episodes=20,
                                   source=str(OLD), shard=3,
                                   global50='Continue the already-running original job pt-n2m3fisv; no duplicate Global50 writer',
                                   inventory=str(ROOT/'RECOVERY_INVENTORY.json')),
        shard_methods={str(i): (['restore1_cg', 'exchange1_cg'] if i % 2 == 0 else
                                ['exchange1_cg', 'restore1_cg']) for i in range(4)},
        task_partition='4 shards x3 tasks x2 methods x20 episodes; shard3 first resumes only missing Global60 dustbin baseline episodes; existing Global50 worker continues separately',
        schedules=str(CLIFF / 'SCHEDULES.json'), schedules_sha256=sha(CLIFF / 'SCHEDULES.json'),
        arm_mapping={'restore1_cg': 'restore1', 'exchange1_cg': 'exchange1'},
        layer_calls={'restore1_cg': 139, 'exchange1_cg': 138},
        budget_denominator='300 total positions; first30 mandatory. restore1 skips161/270 eligible positions (139 executed); exchange1 skips162/270 (138 executed).',
        interventions={'restore1': 'Restore zero-based step9/layer2 to Global60',
                       'exchange1': 'Restore step9/layer2 and skip step4/layer29;138 calls'},
        selection='Both arms approved after offline diagnostic; no further selection or fitting during SR evaluation',
        authorization='User: ok，可以试试 — paired closed-loop SR for the two repaired schedules',
        dependency='All240 canonical scenes exist; prior repair shards0-2 and old Global60 are FAILED; original shard3 continues Global50; no duplicate baseline writer',
        previous_attempt=str(PREVIOUS), previous_manifest_sha256=sha(PREVIOUS/'MANIFEST.json'),
        runtime_fix='Create both adapt_infer bindings before installing wrapper; explicitly switch shared runner for eager validation and always restore CG',
        gpu_preflight='Shard0 validates both arms on the real paired scene/model before scored actions; other shards submitted only after hash-verified GPU preflight PASS',
        global60_baseline=str(OLD),
        execution='Fixed mask Compile+CUDA Graph; no online probe/predictor; original fresh video prefill',
        timing='Steady infer_action through CPU action return; excludes preprocessing, warmup and simulation. Historical baselines may use different GPU allocations, so cross-job timing is descriptive, not a controlled speedup.',
        recovery='Hash-checked per-episode continuation; zero automatic platform retries; no scene replacement or outcome filtering',
        task_method_timeout_seconds=21600, max_running_seconds=43200,
        limitations=[
            '12 seen tasks x20 episodes; reused paired scenes, not unseen-task or fresh-blind validation.',
            'Candidate repairs motivated by reused offline exploration; report both methods.',
            'SR uncertainty uses paired task/episode resampling, not independent replans.',
            'Historical baseline planning latencies are not measured on the same new allocation.',
            'Complete12-task comparisons require all240 episodes per method; missing is not failure.'])
    write(ROOT / 'PROTOCOL.json', protocol)
    shutil.copyfile(OLD / 'TASKS.json', ROOT / 'TASKS.json')
    for name in ('scene_state.py', 'admission.py'):
        shutil.copyfile(OLD / name, ROOT / name)
    simulator = ROOT / 'robotwin_root'
    (simulator / 'script').mkdir(parents=True, exist_ok=True)
    for path in (OLD / 'robotwin_root').iterdir():
        if path.name != 'script' and not (simulator / path.name).exists():
            (simulator / path.name).symlink_to(path.resolve(), target_is_directory=True)
    for path in (OLD / 'robotwin_root/script').iterdir():
        target = simulator / 'script' / path.name
        if path.is_file() and path.name == 'eval_policy.py':
            shutil.copyfile(path, target)
        elif path.is_file() and not target.exists():
            target.symlink_to(path.resolve())
    bank = read(CLIFF / 'SCHEDULES.json')
    chosen = [a for a in bank['arms'] if a['name'] in ('restore1', 'exchange1')]
    assert len(chosen) == 2 and {a['name']: a['calls'] for a in chosen} == {'restore1': 139, 'exchange1': 138}
    write(ROOT / 'REPAIR_SCHEDULES.json', dict(arms=chosen, source=str(CLIFF / 'SCHEDULES.json'),
                                             source_sha256=sha(CLIFF / 'SCHEDULES.json')))
    pairing = {}
    for task in protocol['tasks']:
        for episode in range(20):
            path = PARENT / 'pairs' / task / f'{episode:04d}.json'
            pair = read(path)
            assert pair['manifest_sha256'] == sha(PARENT / 'MANIFEST.json')
            assert pair['episode_id'] == episode
            pairing[str(path)] = sha(path)
    write(ROOT / 'CANONICAL_SCENES.json', dict(files=pairing, count=240, policy_outcome_filtering=False))
    template = read(OLD / 'jobs/0/plan.json')
    for shard in range(4):
        plan = dict(template, name=f'fastwam-cache-repair-sr-s{shard}-20261030-v2',
                    command=f'timeout --signal=TERM --kill-after=60s 43200 bash {ROOT}/worker.sh {shard}',
                    tasks=protocol['shard_tasks'][str(shard)], methods=protocol['methods'],
                    authorization=protocol['authorization'],
                    scope='Paired restore1/exchange1 SR;3tasks x20episodes x2methods; shard0 runs GPU preflight first; shard3 resumes only missing original Global60 baseline episodes; existing Global50 worker remains active')
        plan.pop('method', None)
        plan.pop('canonical_scene_producer', None)
        write(ROOT / 'jobs' / str(shard) / 'plan.json', plan)
    write(ROOT / 'PREPARATION.json', dict(new_rollouts=480, baseline_continuation=remaining,
          canonical_scenes=240, original_evaluator_unchanged=sha(simulator/'script/eval_policy.py') == sha(OLD/'robotwin_root/script/eval_policy.py'),
          no_refit=True, source_masks_sha256=sha(CLIFF/'SCHEDULES.json')))
    print('PREPARED 480 repaired rollouts plus', remaining, 'missing baseline rollouts')


if __name__ == '__main__':
    main()
