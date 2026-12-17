"""Freeze per-task full BAC schedules for the FastWAM 50-task paired evaluation."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import uuid

import numpy as np

CAL = Path(__file__).resolve().parent
ROOT = CAL.parent
AUDIT = ROOT.parent
SOURCE = AUDIT / "task_terminal97_all50_20261125_v1"
ORIG = AUDIT / "full_bac_20261021_v1"
BASE = AUDIT / "action_residual_acs_20261019_v1"
FRONT = AUDIT / "corrected_budget_frontier_20261108_v1"
sys.path.insert(0, str(ORIG))
from bac_schedule import KINDS, optimal_updates, bubbling_union

POOL = SOURCE / "inputs/calibration"
TASKS = CAL / "tasks"
TOP_K = 5
PINNED_INPUTS = "5ca6e4073b519aa51680dbaf861d52d685352996700a30245e746250dca0d415"
VERIFIED_INPUT_DIGEST = "88f06eb396be2d40acb378a5f830720e9536227224a74992d4d69ae33f8a62b5"
PINNED_COHORT = "f82f295f755ed65793a33945870a6a7a341e811359731d1eb49ab21611188d7e"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 ** 2), b''):
            h.update(part)
    return h.hexdigest()


def digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def seal(path, value):
    if path.exists():
        assert read(path) == value, f'Existing calibration provenance mismatch: {path}'
    else:
        write(path, value)
    return sha(path)


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def cohort():
    verified = read(POOL/'VERIFIED.json')
    assert sha(POOL/'INPUTS.json') == PINNED_INPUTS
    assert verified['cohort_sha256'] == sha(SOURCE/'COHORT.json') == PINNED_COHORT
    rows = read(POOL/'INPUTS.json')
    assert verified['inputs_sha256'] == digest(rows) == VERIFIED_INPUT_DIGEST
    raw = read(SOURCE/'COHORT.json')
    expected = {(r['task'], r['episode_index'], f) for r in raw['episodes']
                if r['split'] == 'calibration' for f in r['frames']}
    actual = {(r['task'], r['episode_index'], r['frame_index']) for r in rows}
    assert expected == actual and len(rows) == len(actual) == 1200
    assert len({r['episode_index'] for r in rows}) == 400
    by_task = defaultdict(list)
    for row in rows:
        assert row['split'] == 'calibration'
        by_task[row['task']].append(row)
    assert len(by_task) == 50 and set(by_task) == set(raw['tasks'])
    for task, group in by_task.items():
        group.sort(key=lambda r: (r['episode_index'], r['frame_index']))
        counts = Counter(r['episode_index'] for r in group)
        assert len(counts) == 8 and set(counts.values()) == {3}, task
    return by_task


def protocol(groups):
    origin = read(ORIG/'manifest.json')
    assert sha(ORIG/'manifest.json') == '6a103e4d8166ee14e3808bc65d918a4dc93e65e6bee1f164a1665456a557d984'
    for name in ('bac_schedule.py','bac_runtime.py','official_reference/BACInfer/analysis/optimal_cache_scheduler.py',
                 'official_reference/BACInfer/analysis/bu_block_selection.py',
                 'official_reference/BACInfer/core/diffusion_cache_wrapper.py'):
        assert sha(ORIG/name) == origin['files'][name], name
    for name in ('model_io.py','legacy_runtime.py','runtime.py','protocol.py','source_manifest.json',
                 'experiment_manifest.json','BASE_EXECUTION_MANIFEST.json'):
        assert sha(BASE/name) == origin['base_files'][name], name
    assert sha(FRONT/'SCHEDULES.json') == 'e1bf1499e7e8e94cbdb77fe7e8bdc9e8726b15e127a2dcf5b4625bd36ac3ce6f'
    baseline = next(a for a in read(FRONT/'SCHEDULES.json')['arms'] if a['name'] == 'global75')
    quotas = (~np.asarray(baseline['mask'], dtype=bool)).sum(0).tolist()
    assert quotas == baseline['updates_per_layer'] and Counter(quotas) == {3:23, 4:7}
    deps = [Path(__file__), ROOT/'run_calibration.sh', FRONT/'run_experiment.py', ORIG/'manifest.json',
            FRONT/'SCHEDULES.json', POOL/'VERIFIED.json']
    return dict(inputs_sha256=PINNED_INPUTS, cohort_sha256=PINNED_COHORT, tasks=sorted(groups),
                states=1200, episodes=400, episodes_per_task=8, states_per_episode=3,
                branch_order=list(KINDS), steps=10, layers=30,
                algorithm='Independent cosine ACS per branch, per-task top-5 all-pair L1 BUA, union all downstream FFN steps',
                mask_convention='[denoising step, 3*layer + branch], true=skip',
                nominal_optional_skip_fraction=.75, quota_scope='before BUA, includes denoising step 0',
                quota_origin='Historical FastWAM global75 counts per layer, copied to each of its three branches; every ACS update location re-solved',
                updates_per_layer=quotas, raw_submodule_calls=3*sum(quotas), optional_submodule_positions=810,
                top_k=TOP_K, source=read(ORIG/'official_reference/ORIGIN.json'),
                code_sha256={str(p):sha(p) for p in deps})


def make_schedule(cosine, l1, quotas):
    assert cosine.shape == (90,10,10) and l1.shape == (90,)
    assert np.isfinite(cosine).all() and np.isfinite(l1).all() and np.all(l1 >= 0)
    raw = np.zeros((10, 90), dtype=bool)
    for b, count in enumerate(np.repeat(quotas, len(KINDS))):
        raw[optimal_updates(cosine[b], int(count)), b] = True
    final, selected = bubbling_union(raw, l1, TOP_K)
    assert raw[0].all() and final[0].all() and not np.any(raw & ~final)
    assert int(raw.sum()) == 291 and len(selected) == TOP_K
    for b in range(90):
        expected = raw[:, b].copy()
        if b in selected:
            expected |= raw[:, (b//3)*3+2::3].any(axis=1)
        assert np.array_equal(final[:, b], expected)
    raw_mask, mask = (~raw).tolist(), (~final).tolist()
    fresh = {name:int(final[:,i::3].sum()) for i,name in enumerate(KINDS)}
    return dict(mask=mask, raw_mask=raw_mask, mask_sha256=digest(mask), raw_mask_sha256=digest(raw_mask),
                raw_submodule_calls=int(raw.sum()), fresh_submodule_calls=int(final.sum()), fresh_by_kind=fresh,
                updates_added_by_bua=int(final.sum()-raw.sum()), selected_blocks=selected,
                selected_names=[f'{b//3}.{KINDS[b%3]}' for b in selected], top_k=TOP_K,
                actual_skipped_fraction_all=float((~final).mean()),
                actual_skipped_fraction_optional=float((~final)[1:].mean()))


def runtime():
    from bac_runtime import BACLoop, Collector
    spec = importlib.util.spec_from_file_location('full_bac_frontier', FRONT/'run_experiment.py')
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    rt.import_runtime()
    runtime_dir = CAL/'runtime'/f'{socket.gethostname()}_{os.getpid()}_{uuid.uuid4().hex[:8]}'
    runtime_dir.mkdir(parents=True)
    model, meta = rt.load_model(runtime_dir)
    write(runtime_dir/'RUNTIME.json', meta)
    obs = Collector()
    infer = rt.adapt_infer(model, BACLoop(model, observer=obs))
    return rt, model, infer, obs, runtime_dir/'RUNTIME.json'


def validate_stats(cosine, l1):
    assert cosine.shape == (90,10,10) and l1.shape == (90,)
    assert np.isfinite(cosine).all() and np.isfinite(l1).all() and (l1>=0).all()
    assert np.abs(cosine).max() < 1.001
    np.testing.assert_allclose(cosine, cosine.transpose(0,2,1), atol=1e-5)


def state_stats(row, task_dir, spec_sha, get_model):
    key = [row['task'], row['episode_index'], row['frame_index']]
    path = task_dir/'states'/f"ep{key[1]:06d}_f{key[2]:04d}.npz"
    stamp = path.with_suffix('.json')
    base = dict(key=key, input_sha256=row['observation_sha256'], protocol_sha256=spec_sha)
    if not stamp.is_file():
        rt, model, infer, obs, runtime_path = get_model()
        with rt.torch.inference_mode():
            kw = rt.stage(rt.load_cpu(row))
            # Original FastWAM returns CPU fp32 action; check all values at every input.
            native = model.infer_action(**kw)['action']
            action = infer(**kw)['action']
            assert rt.torch.isfinite(action).all() and rt.torch.equal(action, native), key
            cos, l1 = obs.statistics()
            obs.entries.clear()
        validate_stats(cos, l1)
        path.parent.mkdir(exist_ok=True, parents=True)
        rt.save_arrays(path, dict(cosine=cos, l1=l1))
        write(stamp, dict(**base, output_sha256=sha(path), native_action_equal=True,
                          runtime=str(runtime_path.relative_to(CAL)),runtime_sha256=sha(runtime_path)))
        print('BAC_CALIBRATED', *key, flush=True)
    rec = read(stamp)
    assert all(rec[k] == v for k,v in base.items()) and rec['native_action_equal'] is True
    assert rec['output_sha256'] == sha(path) and rec['runtime_sha256'] == sha(CAL/rec['runtime'])
    with np.load(path, allow_pickle=False) as stats:
        cosine, l1 = stats['cosine'], stats['l1']
    validate_stats(cosine, l1)
    return cosine, l1, sha(stamp)


def task_schedule(task, rows, quotas, spec_sha, get_model):
    task_dir = TASKS/task
    with locked(task_dir/'worker.lock'):
        estimates = [state_stats(row, task_dir, spec_sha, get_model) for row in rows]
        # Every task has precisely eight episodes x three states; this mean weights episodes equally.
        cosine = np.mean([v[0] for v in estimates], axis=0, dtype=np.float64)
        l1 = np.mean([v[1] for v in estimates], axis=0, dtype=np.float64)
        stats_path = task_dir/'STATISTICS.npz'
        if stats_path.exists():
            with np.load(stats_path, allow_pickle=False) as prev:
                assert np.array_equal(cosine, prev['cosine']) and np.array_equal(l1, prev['l1'])
        else:
            tmp = stats_path.with_suffix('.npz.tmp')
            with tmp.open('wb') as stream:
                np.savez_compressed(stream, cosine=cosine, l1=l1)
            tmp.replace(stats_path)
        entry = make_schedule(cosine, l1, quotas)
        entry.update(task=task, states=len(rows), episodes=len({row['episode_index'] for row in rows}),
                     statistics_sha256=sha(stats_path), state_receipts_sha256=digest([v[2] for v in estimates]),
                     protocol_sha256=spec_sha)
        seal(task_dir/'SCHEDULE.json', entry)
        print('TASK_BAC_READY',task,'raw',entry['raw_submodule_calls'],'post',entry['fresh_submodule_calls'],flush=True)


def aggregate(groups, spec_sha, require_all):
    with locked(CAL/'bank.lock'):
        files = {t:TASKS/t/'SCHEDULE.json' for t in sorted(groups)}
        done = {t:p for t,p in files.items() if p.exists()}
        if len(done) < len(files):
            print('BAC_TASKS_READY',len(done),'/',len(files),flush=True)
            if require_all:
                raise ValueError(f'Missing task schedules: {sorted(set(files)-set(done))}')
            return
        bank = {t:read(p) for t,p in done.items()}
        quotas = read(ROOT/'CALIBRATION_PROTOCOL.json')['updates_per_layer']
        for task, v in bank.items():
            assert v['task'] == task and v['protocol_sha256'] == spec_sha
            assert v['mask_sha256'] == digest(v['mask']) and (v['episodes'],v['states']) == (8,24)
            assert v['fresh_submodule_calls'] == 900 - np.sum(v['mask'])
            assert v['raw_submodule_calls'] == 291
            stats_path = TASKS/task/'STATISTICS.npz'
            assert sha(stats_path) == v['statistics_sha256']
            with np.load(stats_path, allow_pickle=False) as stats:
                validate_stats(stats['cosine'], stats['l1'])
                verified = make_schedule(stats['cosine'], stats['l1'], quotas)
            assert all(v[k] == value for k, value in verified.items()), task
            stamps = [TASKS/task/'states'/f"ep{r['episode_index']:06d}_f{r['frame_index']:04d}.json"
                      for r in groups[task]]
            assert digest([sha(stamp) for stamp in stamps]) == v['state_receipts_sha256']
        data = dict(by_task=bank, inputs_sha256=PINNED_INPUTS, cohort_sha256=PINNED_COHORT, protocol_sha256=spec_sha)
        bank_sha = seal(ROOT/'SCHEDULES.json', data)
        seal(ROOT/'CALIBRATION_COMPLETE.json', dict(tasks=len(bank), states=1200, episodes=400,
             schedules_sha256=bank_sha, inputs_sha256=PINNED_INPUTS, cohort_sha256=PINNED_COHORT, protocol_sha256=spec_sha))
        print('BAC50_BANK_READY', bank_sha, flush=True)


def main():
    parser = argparse.ArgumentParser()
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--check', action='store_true')
    stages.add_argument('--seal', action='store_true')
    stages.add_argument('--assemble', action='store_true')
    stages.add_argument('--task', help='Calibrate just one native task')
    args = parser.parse_args()
    groups = cohort()
    spec = protocol(groups)
    if args.check:
        if (ROOT/'CALIBRATION_PROTOCOL.json').is_file():
            assert read(ROOT/'CALIBRATION_PROTOCOL.json') == spec
        print('BAC50_INPUTS_OK 50 tasks, 400 demonstrations, 1200 inputs, pre-BUA 291 branches',flush=True)
        return
    with locked(CAL/'protocol.lock'):
        spec_sha = seal(ROOT/'CALIBRATION_PROTOCOL.json', spec)
    if args.seal:
        print('BAC50_PROTOCOL_SEALED', spec_sha, flush=True)
        return
    if not args.assemble:
        selected = [args.task] if args.task is not None else sorted(groups)
        assert all(task in groups for task in selected)
        model = None
        def get_model():
            nonlocal model
            if model is None:
                model = runtime()
            return model
        for task in selected:
            task_schedule(task, groups[task], spec['updates_per_layer'], spec_sha, get_model)
    aggregate(groups, spec_sha, require_all=args.task is None)


if __name__ == '__main__':
    main()
