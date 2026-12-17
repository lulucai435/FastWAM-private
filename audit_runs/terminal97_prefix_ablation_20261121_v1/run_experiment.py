"""Static corrected-mask frontier on fixed development inputs, without a probe.

Each small graph bank has private CUDA graph pools and includes Full/global50
anchors. Quality uses compiled Full on the same input/backend; backend drift is
diagnostic only. Wall timing includes native upstream and CPU action return.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'action_residual_acs_20261019_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def save_arrays(path, values):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temp.replace(path)


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    assert values.size and np.isfinite(values).all()
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                p90=float(np.percentile(values, 90)), p95=float(np.percentile(values, 95)), max=float(values.max()),
                min=float(values.min()), samples=values.tolist())


def errors(value, reference):
    delta = np.asarray(value, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    assert delta.shape == (32, 14) and np.isfinite(delta).all()
    return dict(rmse8=float(np.sqrt(np.mean(delta[:8] ** 2))),
                rmse32=float(np.sqrt(np.mean(delta ** 2))),
                max_abs8=float(np.abs(delta[:8]).max()), max_abs32=float(np.abs(delta).max()))


def validate_inputs(options):
    config = read(ROOT / 'PROTOCOL.json')
    document = read(ROOT / 'COHORT.json')
    states = document['states']
    arms = read(ROOT / 'SCHEDULES.json')['arms']
    assert states and len({state['state_id'] for state in states}) == len(states)
    assert len({state['id'] for state in states}) == len(states)
    by_id = {state['id']: state['state_id'] for state in states}
    timed = document.get('timing_state_ids', document.get('timing_ids'))
    assert timed, 'Freeze timing state IDs in COHORT.json before execution'
    timed = [by_id[item] if isinstance(item, int) else item for item in timed]
    assert len(set(timed)) == len(timed) and set(timed) <= {s['state_id'] for s in states}
    for state in states:
        assert state.get('split') == 'train', 'Only exposed development states are authorized'
        assert sha(state['file']) == state['observation_sha256'], state['file']
        with np.load(state['file'], allow_pickle=False) as data:
            assert {'prompt', 'input_image', 'proprio', 'initial_noise'} <= set(data.files)
    assert arms and len({arm['name'] for arm in arms}) == len(arms)
    mask_keys = set()
    for arm in arms:
        assert re.fullmatch(r'[A-Za-z0-9_-]+', arm['name'])
        mask = np.asarray(arm['mask'])
        assert mask.dtype == np.bool_ and mask.shape == (10, 30)
        assert not mask[0].any() and not mask.all(axis=1).any()
        if arm['calls'] == 97:
            assert not mask[-1].any()
        assert int((~mask).sum()) == arm['calls']
        assert mask.tobytes() not in mask_keys, 'Deduplicate masks before measuring'
        mask_keys.add(mask.tobytes())
    full = [arm['name'] for arm in arms if arm['calls'] == 300]
    assert len(full) == 1
    global50 = next(arm for arm in arms if arm['name'] == 'global50')
    assert global50['calls'] == 165
    anchors = [full[0], 'global50']
    timing = dict(rounds=7, warmup=2, action_repeats=3, **{})
    timing.update(config.get('timing', {}))
    for name in ('rounds', 'warmup', 'action_repeats'):
        override = getattr(options, name)
        timing[name] = int(override if override is not None else timing[name])
        assert timing[name] >= (0 if name == 'warmup' else 1)
    size = options.arms_per_batch or config.get('batch_candidates', config.get('resource', {}).get('arms_per_batch', 4))
    assert size > 0
    candidates = [arm['name'] for arm in arms if arm['name'] not in anchors]
    if 'candidate_order' in config:
        assert len(config['candidate_order']) == len(candidates)
        assert set(config['candidate_order']) == set(candidates)
        candidates = list(config['candidate_order'])
    batches = [anchors + candidates[i:i + size] for i in range(0, len(candidates), size)] or [anchors]
    identity = {name.replace('.json', '').lower() + '_sha256': sha(ROOT / name)
                for name in ('PROTOCOL.json', 'COHORT.json', 'SCHEDULES.json')}
    identity['run_experiment_sha256'] = sha(__file__)
    if (ROOT / 'SOURCE_MANIFEST.json').exists():
        identity['source_manifest_sha256'] = sha(ROOT / 'SOURCE_MANIFEST.json')
    return config, states, timed, arms, anchors, timing, batches, identity


def import_runtime():
    global torch, ActionLoop, GraphLoop, adapt_infer, signature, load_model
    import torch
    sys.path.insert(0, str(BASE))
    from runtime import ActionLoop
    from legacy_runtime import GraphLoop, adapt_infer, signature
    from model_io import load_model
    for name in ('runtime', 'legacy_runtime', 'model_io', 'protocol'):
        assert Path(sys.modules[name].__file__).resolve() == BASE / f'{name}.py'


def array(value):
    result = value.detach().float().cpu().numpy().copy()
    if result.shape == (1, 32, 14):
        result = result[0].copy()
    assert result.shape == (32, 14) and np.isfinite(result).all(), 'Nonfinite/wrong-shape action'
    return result


def load_cpu(state):
    # The checksum was already validated before loading the model; check again
    # before consuming an observation so a changed input fails closed.
    assert sha(state['file']) == state['observation_sha256']
    with np.load(state['file'], allow_pickle=False) as raw:
        return dict(prompt=str(raw['prompt'].item()),
                    input_image=torch.from_numpy(raw['input_image'].copy()),
                    proprio=torch.from_numpy(raw['proprio'].copy()),
                    initial_noise=torch.from_numpy(raw['initial_noise'].copy()))


def stage(cpu):
    return dict(prompt=cpu['prompt'], input_image=cpu['input_image'].to('cuda', torch.bfloat16),
                proprio=cpu['proprio'].to('cuda', torch.bfloat16),
                initial_noise=cpu['initial_noise'].clone(), seed=None,
                action_horizon=32, num_inference_steps=10, sigma_shift=5.,
                rand_device='cpu', tiled=False, compile_action_infer=False)


class Capture:
    def __init__(self, model):
        self.loop, self.args = ActionLoop(model), None

    def __call__(self, *args):
        self.args = args
        return self.loop(*args)


class Counter:
    def __init__(self, mask):
        self.mask, self.visits, self.fresh = mask, 0, 0
        self.per_step = [0] * 10

    def __call__(self, step, layer, before, after, residual, skip):
        assert (step, layer) == divmod(self.visits, 30)
        assert bool(skip) == self.mask[step][layer]
        self.visits += 1
        if not skip:
            self.fresh += 1
            self.per_step[step] += 1

    def result(self):
        assert self.visits == 300
        assert self.fresh == sum(not item for row in self.mask for item in row)
        return dict(visits=self.visits, fresh=self.fresh, per_step=self.per_step)


class SingleSignatureGraph:
    """Reuse the sealed private-pool GraphLoop, retaining one shape per arm.

    A shape change drops the old graph before capture. No shared memory pool is
    used across arms; every persistent action is copied to CPU before replay.
    """
    def __init__(self, loop):
        self.graph = GraphLoop(loop)

    def __call__(self, *args):
        key = signature(args)
        if self.graph.entries and key not in self.graph.entries:
            assert self.graph.allow_capture, 'New signature during steady-state measurement'
            torch.cuda.synchronize()
            self.graph.entries.clear()
            gc.collect()
            torch.cuda.empty_cache()
        return self.graph(*args)


def compile_counter():
    from torch._dynamo.utils import counters
    return int(counters['stats']['unique_graphs'])


def capture_inputs(model, state):
    cpu = load_cpu(state)
    capture = Capture(model)
    infer = adapt_infer(model, capture)
    reference = array(infer(**stage(cpu))['action'])
    assert len(capture.args) == 8
    return cpu, infer, capture.args, reference


def memory():
    free, total = torch.cuda.mem_get_info()
    return dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), free_bytes=free, total_bytes=total)


def progress(out, **kwargs):
    value = dict(time=time.time(), output=str(out), **kwargs)
    dump(out / 'PROGRESS.json', value)
    dump(ROOT / 'PROGRESS.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def measure_action(runner, args, repeats):
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        runner(*args)
    end.record()
    end.synchronize()
    event = begin.elapsed_time(end) / repeats
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        runner(*args)
    torch.cuda.synchronize()
    return event, (time.perf_counter() - start) * 1000 / repeats


def run_batch(model, out, batch_id, names, arms_by_name, states, timed, anchors, timing, config):
    folder = out / 'batches' / f'batch_{batch_id:03d}'
    folder.mkdir(parents=True, exist_ok=False)
    plain = {name: ActionLoop(model, mask=None if name == anchors[0] else arms_by_name[name]['mask'],
                              compiled=True) for name in names}
    runners = {name: SingleSignatureGraph(plain[name]) for name in names}
    observed, diagnostics = {}, {}
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    # Complete all frozen quality inputs in this bank before its timing pass.
    for state_index, state in enumerate(states):
        state_folder = folder / 'states' / f"state_{state['id']:05d}"
        state_folder.mkdir(parents=True, exist_ok=False)
        progress(out, stage='quality', batch=batch_id, state=state['state_id'])
        cpu, infer, args, eager_full = capture_inputs(model, state)
        if state_index == 0:
            np.testing.assert_array_equal(array(model.infer_action(**stage(cpu))['action']), eager_full)
        actions = {}
        for name in names:
            progress(out, stage='compile_and_quality', batch=batch_id, state=state['state_id'], arm=name)
            runners[name].graph.allow_capture = True
            if state_index == 0:
                counter = Counter(arms_by_name[name]['mask'])
                counted = array(ActionLoop(model, mask=arms_by_name[name]['mask'], observer=counter)(*args))
                observed[name] = counter.result()
                assert observed[name]['fresh'] == arms_by_name[name]['calls']
                eager = eager_full if name == anchors[0] else counted
            compiled = array(plain[name](*args))
            actions[name] = array(runners[name](*args))
            np.testing.assert_array_equal(actions[name], compiled)
            np.testing.assert_array_equal(array(runners[name](*args)), compiled)
            if state_index == 0:
                error = errors(compiled, eager)
                limits = config.get('numeric_gate', {})
                diagnostics[name] = dict(errors=error, report_only=True,
                    within_legacy_diagnostic_floor=(error['rmse32'] <= limits.get('rmse32_max', .02)
                                                   and error['max_abs32'] <= limits.get('max_abs_max', .25)))
                # Distinct input A-B-A verifies graph input copies and replay state.
                other = (args[0].clone(), *args[1:])
                other[0].add_(.125)
                altered = array(plain[name](*other))
                assert not np.array_equal(altered, compiled), 'Perturbed input ineffective'
                np.testing.assert_array_equal(array(runners[name](*other)), altered)
                np.testing.assert_array_equal(array(runners[name](*args)), compiled)
                del other, altered, eager, counted
        rows = [dict(arm=name, calls=arms_by_name[name]['calls'],
                     errors=errors(actions[name], actions[anchors[0]])) for name in names]
        save_arrays(state_folder / 'actions.npz', dict(eager_full=eager_full, **actions))
        dump(state_folder / 'metrics.json', dict(state=state, rows=rows,
             same_backend_reference=anchors[0], compiled_plain_graph_exact=True,
             compiled_repeat_exact=True, memory=memory()))
        del cpu, infer, args, actions, eager_full, compiled
        model._audit_runner = None
    dump(folder / 'QUALITY_COMPLETE.json', dict(states=len(states), arms=names,
         actual_eager_counts_first_state=observed, eager_compiled_first_state_diagnostics=diagnostics,
         diagnostic_state_id=states[0]['state_id'], memory=memory(), elapsed_seconds=time.time() - began))
    for state in states:
        if state['state_id'] not in timed:
            continue
        state_folder = folder / 'states' / f"state_{state['id']:05d}"
        progress(out, stage='timing_warmup', batch=batch_id, state=state['state_id'])
        cpu, infer, args, eager_full = capture_inputs(model, state)
        with np.load(state_folder / 'actions.npz', allow_pickle=False) as saved:
            expected = {name: saved[name].copy() for name in names}
            np.testing.assert_array_equal(eager_full, saved['eager_full'])
        for name in names:
            runners[name].graph.allow_capture = True
            np.testing.assert_array_equal(array(runners[name](*args)), expected[name])
            model._audit_runner = runners[name]
            # Always check the native upstream path even if warmup is set to zero.
            for _ in range(max(1, timing['warmup'])):
                np.testing.assert_array_equal(array(infer(**stage(cpu))['action']), expected[name])
            runners[name].graph.allow_capture = False
        captures_before = {name: runner.graph.capture_count for name, runner in runners.items()}
        compiled_before = compile_counter()
        rng = np.random.default_rng(20261108 + int(state['id']) + 10000 * batch_id)
        orders = [rng.permutation(names).tolist() for _ in range(timing['rounds'])]
        samples = {name: dict(action_event=[], action_wall=[], model_wall=[]) for name in names}
        torch.cuda.reset_peak_memory_stats()
        for iteration, order in enumerate(orders):
            progress(out, stage='timing', batch=batch_id, state=state['state_id'], round=iteration)
            for name in order:
                event, wall = measure_action(runners[name], args, timing['action_repeats'])
                samples[name]['action_event'].append(event)
                samples[name]['action_wall'].append(wall)
                model._audit_runner = runners[name]
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = infer(**stage(cpu))['action']
                torch.cuda.synchronize()
                samples[name]['model_wall'].append((time.perf_counter() - start) * 1000)
                np.testing.assert_array_equal(array(result), expected[name])
        assert compiled_before == compile_counter(), 'Compilation occurred during timing'
        assert captures_before == {name: runner.graph.capture_count for name, runner in runners.items()}
        metrics = read(state_folder / 'metrics.json')
        for row in metrics['rows']:
            row['timing'] = {key: dict(distribution(values), unit='ms')
                             for key, values in samples[row['arm']].items()}
            row['latency_ratio_to_anchors'] = {
                anchor: {key: row['timing'][key]['median'] / float(np.median(samples[anchor][key]))
                         for key in samples[anchor]} for anchor in anchors}
        metrics.update(timing_orders=orders, no_compile_or_capture_during_timing=True, timing_memory=memory())
        dump(state_folder / 'metrics.json', metrics)
        del cpu, infer, args, expected, eager_full, result
        model._audit_runner = None
    dump(folder / 'COMPLETE.json', dict(arms=names, quality_states=len(states), timing_states=len(timed),
         elapsed_seconds=time.time() - began, graphs={name: dict(captures=runner.graph.capture_count,
         capture_seconds=runner.graph.capture_seconds, resident_signatures=len(runner.graph.entries))
         for name, runner in runners.items()}, memory=memory()))
    for runner in runners.values():
        runner.graph.entries.clear()
    del runners, plain
    model._audit_runner = None
    gc.collect()
    torch.cuda.empty_cache()


def summarize(out, states, timed, arms, anchors, batches, identity):
    by_arm = {arm['name']: [] for arm in arms}
    batch_anchors = []
    anchor_reference = {}
    for batch_id, names in enumerate(batches):
        folder = out / 'batches' / f'batch_{batch_id:03d}'
        assert (folder / 'COMPLETE.json').exists()
        metrics = [read(folder / 'states' / f"state_{state['id']:05d}" / 'metrics.json') for state in states]
        for anchor in anchors:
            for state in states:
                with np.load(folder / 'states' / f"state_{state['id']:05d}" / 'actions.npz', allow_pickle=False) as data:
                    key = (anchor, state['state_id'])
                    if key in anchor_reference:
                        np.testing.assert_array_equal(data[anchor], anchor_reference[key])
                    else:
                        anchor_reference[key] = data[anchor].copy()
        for name in names:
            rows = [next(row for row in metric['rows'] if row['arm'] == name) for metric in metrics]
            quality = {key: distribution([row['errors'][key] for row in rows])
                       for key in ('rmse8', 'rmse32', 'max_abs8', 'max_abs32')}
            timed_rows = [row for row in rows if 'timing' in row]
            assert len(timed_rows) == len(timed)
            latency = {key: distribution([row['timing'][key]['median'] for row in timed_rows])
                       for key in ('action_event', 'action_wall', 'model_wall')}
            normalized = {anchor: {key: distribution([row['latency_ratio_to_anchors'][anchor][key]
                                                    for row in timed_rows])
                                  for key in latency} for anchor in anchors}
            entry = dict(batch=batch_id, quality=quality, latency_state_medians_ms=latency,
                         latency_ratios_to_same_batch_anchors=normalized,
                         actual_eager_count=read(folder / 'QUALITY_COMPLETE.json')['actual_eager_counts_first_state'][name])
            by_arm[name].append(entry)
            if name in anchors:
                batch_anchors.append(dict(arm=name, batch=batch_id, latency_state_medians_ms=latency))
    result_arms = []
    for arm in arms:
        entries = by_arm[arm['name']]
        assert entries
        result_arms.append(dict(name=arm['name'], calls=arm['calls'], family=arm.get('family'),
                               source=arm.get('source'), batches=entries))
    summary = dict(**identity, quality_states=len(states), timing_states=len(timed), arms=result_arms,
                   anchor_timing_by_batch=batch_anchors, cross_batch_anchor_actions_exact=True,
                   all_required_gates_passed=True, development_only=True, sr_measured=False,
                   dynamic_policy_measured=False,
                   quality_scope='RMSE against compiled Full300 on identical state/noise; first8 and full32 actions',
                   latency_scope='State medians of interleaved rounds. Full plan includes decoded CPU staging, native world prefill, action loop, CPU action return; excludes model load, NPZ decoding, compilation/capture, simulator.',
                   comparison_scope='Compare candidates with their same-batch anchors; raw timings across batches may drift. No SR or achievable dynamic allocation upper bound follows from offline RMSE.')
    dump(out / 'SUMMARY.json', summary)
    lines = ['# 修正预算静态质量—速度扫描', '',
             f'{len(states)}个固定开发状态评估误差；原{len(timed)}个烟测状态计时。未测闭环SR或动态预算策略。', '',
             '| 方案 | fresh调用 | RMSE前8均值 | RMSE前8 P95 | RMSE全32均值 | 动作ms | 完整plan ms | 同batch plan/global50 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in result_arms:
        entry = arm['batches'][0]
        q, latency = entry['quality'], entry['latency_state_medians_ms']
        ratio = entry['latency_ratios_to_same_batch_anchors']['global50']['model_wall']['mean']
        lines.append(f"| {arm['name']} | {arm['calls']} | {q['rmse8']['mean']:.6f} | {q['rmse8']['p95']:.6f} | {q['rmse32']['mean']:.6f} | {latency['action_wall']['mean']:.3f} | {latency['model_wall']['mean']:.3f} | {ratio:.5f} |")
    lines += ['', '延迟为逐状态多轮中位数的均值。Full/global50每batch重测；表中锚显示首batch，全部重复值及相对双锚比率保存在SUMMARY.json。跨batch的细微原始时延差不能直接宣称优势。', '',
              '质量以同backend compiled Full300为参考。调用数由首状态eager逐block observer核实；同mask eager/compiled差异只诊断，不用候选对Full的误差阈值挡停。每状态plain compiled与graph精确一致，计时无编译或capture；图使用独立pool，每arm仅保留一个输入signature，batch结束释放。', '',
              '完整plan包含已解码输入搬运、原生世界预填充和CPU动作返回；不含模型加载、磁盘解码、编译或模拟器。误差扫描不能代替成功率实验。']
    (out / 'REPORT_ZH.md').write_text('\n'.join(lines) + '\n')
    dump(out / 'COMPLETE.json', dict(**identity, quality_states=len(states), timing_states=len(timed),
         files={name: sha(out / name) for name in ('SUMMARY.json', 'REPORT_ZH.md')}))


def run(options):
    config, states, timed, arms, anchors, timing, batches, identity = validate_inputs(options)
    plan = dict(quality_states=[state['state_id'] for state in states], timing_state_ids=timed,
                arms=len(arms), anchors=anchors, batches=batches, timing=timing, **identity)
    if options.validate_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    out = ROOT / 'attempts' / options.attempt
    if options.summarize_only:
        summarize(out, states, timed, arms, anchors, batches, identity)
        return
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'STARTED.json', dict(started=time.time(), **plan))
    try:
        import_runtime()
        with torch.inference_mode():
            model, metadata = load_model(out)
            import torch._dynamo.config as dynamo_config
            dynamo_config.cache_size_limit = 1024
            dynamo_config.accumulated_cache_size_limit = 4096
            dump(out / 'RUNTIME.json', dict(**metadata, **identity, development_only=True,
                 sr_measured=False, dynamic_policy_measured=False,
                 graph_policy='Private pool per arm, one resident signature; release at batch boundary',
                 plan=plan))
            by_name = {arm['name']: arm for arm in arms}
            for batch_id, names in enumerate(batches):
                run_batch(model, out, batch_id, names, by_name, states, timed, anchors, timing, config)
            summarize(out, states, timed, arms, anchors, batches, identity)
            progress(out, stage='complete')
    except BaseException as exc:
        dump(out / 'FAILED.json', dict(error=repr(exc), traceback=traceback.format_exc(), time=time.time()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--validate-only', action='store_true', help='CPU-only hashes, cohort, masks and batch plan')
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--action-repeats', type=int)
    parser.add_argument('--arms-per-batch', type=int)
    options = parser.parse_args()
    assert re.fullmatch(r'[A-Za-z0-9_-]+', options.attempt)
    assert not (options.validate_only and options.summarize_only)
    run(options)


if __name__ == '__main__':
    main()
