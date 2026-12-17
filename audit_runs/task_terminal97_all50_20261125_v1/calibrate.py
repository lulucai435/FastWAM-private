"""Construct the task97 and shared50 terminal97 masks from one frozen 50-task pool."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from functools import lru_cache

import numpy as np
import trace_adapter

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent
LEGACY = AUDIT / 'task_terminal97_compare_v1'
BASE = AUDIT / 'action_residual_acs_20261019_v1'
ROSTER = AUDIT / 'cross_task_dynamic_sr_20261125_v1/PROTOCOL.json'
FRONTIER = AUDIT / 'corrected_budget_frontier_20261108_v1/run_experiment.py'
SOLVER = AUDIT / 'acs_allocation_20261101_v1/schedule_solver.py'
sys.path.insert(0, str(SOLVER.parent))
from schedule_solver import mask_score, solve_schedule

CONSTRAINTS = dict(total_calls=97, prefix_layers=3, require_step_coverage=True,
                   terminal_anchor=True, require_optimal=True, time_limit_seconds=300.)
POOL = ROOT / 'inputs/calibration'
STATES = ROOT / 'calibration/states'
TABLES = ROOT / 'calibration/tables'
SOLUTIONS = ROOT / 'calibration/solutions'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def seal(path, value):
    if path.is_file():
        if read(path) != value:
            raise ValueError(f'Existing sealed file disagrees with its sources: {path}')
    else:
        write_json(path, value)
    return sha(path)


def tasks():
    names = read(ROSTER)['tasks']
    assert len(names) == len(set(names)) == 50
    return sorted(names)


def protocol():
    # Model loader separately verifies every pinned model/source dependency and model asset.
    files = [Path(__file__).resolve(), ROOT/'run_calibration.sh', ROOT/'trace_adapter.py',
             LEGACY/'runtime_env.sh', FRONTIER, SOLVER, ROSTER, BASE/'model_io.py',
             BASE/'protocol.py', BASE/'legacy_runtime.py', BASE/'runtime.py',
             BASE/'source_manifest.json', BASE/'experiment_manifest.json', BASE/'BASE_EXECUTION_MANIFEST.json']
    frozen = {
        LEGACY/'runtime_env.sh': '64837afc603dbbdb7676e7ccb8f843774e630633658eca506145f4e20a047195',
        FRONTIER: 'badcbbae83797cdcd4402058eb98ead87c9a960844a4a57ee3d8927e7f1ac036',
        SOLVER: '9b941557c7450e373554b3d5718f28ec77fa394223fdfb797b96eda47caf0b37',
    }
    for path, checksum in frozen.items():
        assert sha(path) == checksum, path
    return dict(tasks=tasks(), files={str(p): sha(p) for p in files}, constraints=CONSTRAINTS,
                asset=read(BASE/'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin'],
                similarity='native full path block residual cosine, [layer,refresh_step,target_step]',
                reduction='mean within each of 8 calibration episodes (3 frames), then mean over episodes; shared50 equally weights 50 task means',
                mask_convention='[denoising_step,layer], true=skip')


def keys(rows):
    return [(r['task'], int(r['episode_index']), int(r['frame_index'])) for r in rows]


def expected():
    e = defaultdict(set)
    episodes = set()
    for row in read(ROOT/'COHORT.json')['episodes']:
        if row['split'] != 'calibration':
            continue
        ep = row['episode_index']
        assert ep not in episodes and len(row['frames']) == len(set(row['frames'])) == 3
        episodes.add(ep)
        e[row['task']].update((row['task'], ep, f) for f in row['frames'])
    assert set(e) == set(tasks()) and len(episodes) == 400
    assert all(len(v) == 24 for v in e.values())
    return e


def task_rows(task, cohort):
    path = POOL/task/'INPUTS.json'
    rows = sorted(read(path), key=lambda r: (r['episode_index'], r['frame_index']))
    assert len(rows) == 24 and set(keys(rows)) == cohort[task], path
    assert all(r['split'] == 'calibration' and len(r['observation_sha256']) == 64 for r in rows)
    return rows


def input_identity(rows):
    return digest([(*k, r['observation_sha256']) for k, r in zip(keys(rows), rows)])


def state_key(row):
    return f"ep{row['episode_index']:06d}_f{row['frame_index']:04d}"


def read_cosine(path):
    with np.load(path, allow_pickle=False) as arrays:
        table = arrays['cosine']
    assert table.shape == (30, 10, 10) and np.isfinite(table).all()
    assert abs(table).max() <= 1.000001
    return table


def numerical_runtime(meta):
    names = ('assets', 'identity', 'torch', 'cuda', 'cudnn', 'dtype', 'H', 'N', 'sigma_shift',
             'timesteps', 'deltas', 'gpu', 'gpu_inventory', 'cpu_threads')
    return {k:meta[k] for k in names}


@lru_cache(maxsize=1)
def runtime_sha():
    return sha(ROOT/'calibration/RUNTIME_MATH.json')


def prior_states(meta):
    receipt, runtime = LEGACY/'TRACE_VALIDATION.json', LEGACY/'runtime/RUNTIME.json'
    if not receipt.is_file() or not runtime.is_file():
        return {}
    assert read(receipt)['observer_matches_native_action_exactly']
    prev = read(runtime)
    if numerical_runtime(meta) != numerical_runtime(prev):
        return {}
    pins = read(LEGACY/'MANIFEST.json')['files']
    version = sha(LEGACY/'compare.py')
    if version != pins.get(str(LEGACY/'compare.py')):
        return {}
    if sha(LEGACY/'COHORT.json') != pins[str(LEGACY/'COHORT.json')]:
        return {}
    if version == '782e98e47c787266d18ae9c7773be05bb013e5d4176bbde1308404ba9a224d26':
        effective = read(LEGACY/'EFFECTIVE_INPUTS.json')
        assert effective['native_cohort_sha256'] == sha(ROOT/'COHORT.json')
        rows = effective['splits']['calibration']
        assert len(rows) == len({tuple(r[:3]) for r in rows}) == 384
        return {tuple(r[:3]): r[3] for r in rows}
    if version != 'e656eaf369d6dd48130fa70bdc4355dfe5e56f19e974b726b0d58819ff3c9b44':
        return {}
    old_inputs = read(LEGACY/'inputs/calibration/INPUTS.json')
    allowed = {(r['task'], r['episode_index'], f) for r in read(LEGACY/'COHORT.json')['episodes']
               if r['split'] == 'calibration' for f in r['frames']}
    assert len(old_inputs) == len(allowed) == 384 and set(keys(old_inputs)) == allowed
    return {k: r['observation_sha256'] for k, r in zip(keys(old_inputs), old_inputs)}


def verified_prior(row, prior):
    k = (row['task'], row['episode_index'], row['frame_index'])
    if prior.get(k) != row['observation_sha256']:
        return None
    base = LEGACY/'calibration'/state_key(row)
    marker, data = base.with_suffix('.json'), base.with_suffix('.npz')
    if not marker.exists():
        return None
    check = read(marker)
    assert check['input_sha256'] == row['observation_sha256'] and sha(data) == check['output_sha256']
    read_cosine(data)
    return data


def check_state(row, spec):
    base = STATES/row['task']/state_key(row)
    marker, data = base.with_suffix('.json'), base.with_suffix('.npz')
    if not marker.exists():
        return None
    record = read(marker)
    assert record['protocol_sha256'] == spec and record['input_sha256'] == row['observation_sha256'], marker
    assert record['runtime_sha256'] == runtime_sha(), marker
    assert record['key'] == list(keys([row])[0]), marker
    assert record['output_sha256'] == sha(data), data
    return record


def collect_task(rows, rt, capture, infer, observer, old, spec, validated):
    for row in rows:
        assert sha(Path(row['file'])) == row['observation_sha256'], row['file']
        if check_state(row, spec):
            continue
        base = STATES/row['task']/state_key(row)
        base.parent.mkdir(parents=True, exist_ok=True)
        data = base.with_suffix('.npz')
        matched = verified_prior(row, old)
        if matched:
            temp = data.with_suffix('.npz.tmp')
            shutil.copyfile(matched, temp)
            temp.replace(data)
            source = str(matched)
        else:
            action = rt.array(infer(**rt.stage(rt.load_cpu(row)))['action'])
            cosine = observer.finish()
            if not validated:
                rt_native = rt.array(rt.ActionLoop(capture.loop.model)(*capture.args))
                np.testing.assert_array_equal(action, rt_native)
                write_json(ROOT/'calibration/TRACE_VALIDATION.json', dict(
                    input_sha256=row['observation_sha256'], protocol_sha256=spec,
                    observer_matches_native_action_exactly=True))
                validated = True
            rt.save_arrays(data, dict(cosine=cosine))
            source = 'full_inference'
        write_json(base.with_suffix('.json'), dict(key=keys([row])[0], input_sha256=row['observation_sha256'],
                   output_sha256=sha(data), protocol_sha256=spec, runtime_sha256=runtime_sha(), source=source))
        print('CALIBRATED', row['task'], state_key(row), source, flush=True)
    return validated


def task_table(task, rows, spec):
    episodes = defaultdict(list)
    evidence = []
    for row in rows:
        receipt = check_state(row, spec)
        if receipt is None:
            raise FileNotFoundError(f'Missing full-state residual: {task}/{state_key(row)}')
        evidence.append(receipt)
        episodes[row['episode_index']].append(read_cosine((STATES/task/state_key(row)).with_suffix('.npz')))
    assert len(episodes) == 8 and all(len(v) == 3 for v in episodes.values())
    mean = np.mean([np.mean(v, axis=0, dtype=np.float64) for v in episodes.values()], axis=0)
    provenance = dict(task=task, input_fingerprint=input_identity(rows), state_receipts_sha256=digest(evidence),
                      inputs_manifest_sha256=sha(POOL/task/'INPUTS.json'), episodes=sorted(episodes),
                      state_count=len(rows), reused_prior=sum(r['source'] != 'full_inference' for r in evidence))
    return mean, provenance


def materialize_table(label, table, evidence, spec):
    path = TABLES/f'{label}.npy'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.with_suffix('.json').is_file():
        assert np.array_equal(np.load(path, allow_pickle=False), table), path
    else:
        temp = path.with_suffix('.npy.tmp')
        with temp.open('wb') as stream:
            np.save(stream, table, allow_pickle=False)
        temp.replace(path)
    return seal(path.with_suffix('.json'), dict(**evidence, table_sha256=sha(path), protocol_sha256=spec))


def validate_result(entry, table):
    mask = np.asarray(entry['mask'])
    assert mask.shape == (10, 30) and mask.dtype == np.bool_
    assert (~mask).sum() == 97 and not mask[0].any() and not mask[-1].any()
    assert not mask[1, :3].any() and not mask.all(axis=1).any()
    assert entry['mask_sha256'] == digest(entry['mask']) and entry['optimal_within_solver_tolerances']
    assert abs(entry['unweighted_score'] - mask_score(table, mask)) < 1e-8


def solve_table(label, table, evidence, spec):
    table_receipt = materialize_table(label, table, evidence, spec)
    path = SOLUTIONS/f'{label}.json'
    if path.is_file():
        result = read(path)
        assert result['table_receipt_sha256'] == table_receipt, path
    else:
        print('SOLVING', label, flush=True)
        result = solve_schedule(table, **CONSTRAINTS)
        result.update(mask_sha256=digest(result['mask']), table_receipt_sha256=table_receipt,
                      table_sha256=sha(TABLES/f'{label}.npy'), table=f'calibration/tables/{label}.npy')
        validate_result(result, table)
        write_json(path, result)
    validate_result(result, table)
    return result


def solve_all(cohort, spec):
    means, by_task, inputs = [], {}, []
    for task in tasks():
        rows = task_rows(task, cohort)
        inputs.extend(rows)
        mean, provenance = task_table(task, rows, spec)
        means.append(mean)
        by_task[task] = solve_table(task, mean, provenance, spec)
    final_rows = sorted(read(POOL/'INPUTS.json'), key=lambda r: (r['task'], r['episode_index'], r['frame_index']))
    assert inputs == final_rows and len(inputs) == 1200
    assert len({r['file'] for r in inputs}) == len(inputs)
    shared = solve_table('shared50', np.mean(means, axis=0), dict(tasks=tasks(),
                         task_tables_sha256={t: by_task[t]['table_sha256'] for t in tasks()}), spec)
    final = dict(by_task=by_task, shared50=shared, protocol_sha256=spec, runtime_sha256=runtime_sha(), cohort_sha256=sha(ROOT/'COHORT.json'),
                 inputs_sha256=sha(POOL/'INPUTS.json'), constraints=CONSTRAINTS)
    bank = seal(ROOT/'SCHEDULES.json', final)
    seal(ROOT/'CALIBRATION_COMPLETE.json', dict(schedules_sha256=bank, protocol_sha256=spec,
         states=1200, episodes=400, task_tables=50, shared_tables=1))
    print('SCHEDULES_READY', bank, flush=True)


def wait_for(path, deadline):
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Timed out waiting for {path}')
        time.sleep(5)


def collect_all(cohort, spec, deadline):
    rt = trace_adapter.load_runtime()
    out = ROOT/'calibration/runtime'
    out.mkdir(exist_ok=True, parents=True)
    model, meta = rt.load_model(out)
    seal(ROOT/'calibration/RUNTIME_MATH.json', numerical_runtime(meta))
    rt.dump(out/'RUNTIME.json', meta)
    old = prior_states(meta)
    observer = trace_adapter.ResidualCosine(rt.torch)
    capture = rt.Capture(model)
    capture.loop = rt.ActionLoop(model, observer=observer)
    infer = rt.adapt_infer(model, capture)
    validated = False
    pending = set(tasks())
    with rt.torch.inference_mode():
        while pending:
            available = sorted(t for t in pending if (POOL/t/'INPUTS.json').exists())
            if not available:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'Missing per-task input manifests: {sorted(pending)}')
                time.sleep(5)
                continue
            for task in available:
                rows = task_rows(task, cohort)
                validated = collect_task(rows, rt, capture, infer, observer, old, spec, validated)
                pending.remove(task)
                print('TASK_CALIBRATED', task, 50-len(pending), '/ 50', flush=True)
    wait_for(POOL/'INPUTS.json', deadline)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['all', 'collect', 'solve', 'check', 'seal'])
    p.add_argument('--wait-input-seconds', type=int, default=86400)
    args = p.parse_args()
    proto = protocol()
    if args.stage == 'check':
        if (ROOT/'COHORT.json').exists():
            cohort = expected()
            ready = [t for t in tasks() if (POOL/t/'INPUTS.json').is_file()]
            for t in ready:
                task_rows(t, cohort)
            print('COHORT', len(cohort), 'tasks, per-task manifests ready', len(ready), '/50')
        if (ROOT/'CALIBRATION_PROTOCOL.json').is_file():
            assert read(ROOT/'CALIBRATION_PROTOCOL.json') == dict(proto, cohort_sha256=sha(ROOT/'COHORT.json'))
        print('PROTOCOL_VALID', len(proto['tasks']), 'tasks; 97 fresh; solver pinned; input target 1200')
        return
    with (ROOT/'calibration.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + args.wait_input_seconds
        wait_for(ROOT/'COHORT.json', deadline)
        cohort = expected()
        spec = seal(ROOT/'CALIBRATION_PROTOCOL.json', dict(proto, cohort_sha256=sha(ROOT/'COHORT.json')))
        if args.stage == 'seal':
            print('SEALED_CALIBRATION_PROTOCOL', spec)
            return
        if args.stage in ('all', 'collect') and not (ROOT/'CALIBRATION_COMPLETE.json').is_file():
            collect_all(cohort, spec, deadline)
        if args.stage in ('all', 'solve'):
            solve_all(cohort, spec)


if __name__ == '__main__':
    main()
