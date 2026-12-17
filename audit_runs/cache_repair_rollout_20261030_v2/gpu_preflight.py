"""Real RoboTwin/Compile+CUDA Graph preflight, isolated from SR episode results.

Run without arguments in the rollout worker environment to test both repairs.
Each arm gets a fresh evaluator subprocess and the original adjust_bottle/0
observation.  The installed infer_action is called twice before any policy
action reaches the environment.  These calls are backend checks, not rollouts.
--check and check_complete() validate receipts without importing GPU libraries.
"""
import argparse
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'gpu_preflight'
METHODS = ('restore1_cg', 'exchange1_cg')
TASK = 'adjust_bottle'
EPISODE = 0


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def check_arm(method, expected_receipt_sha=None, require_exit=True):
    """Fail closed on incomplete, stale, or modified preflight evidence."""
    assert method in METHODS
    path = OUTPUT / 'runs' / method / 'PASS.json'
    if expected_receipt_sha is not None:
        assert sha(path) == expected_receipt_sha, path
    receipt = read(path)
    assert receipt['passed'] is True and receipt['method'] == method
    assert receipt['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert receipt['preflight_source_sha256'] == sha(Path(__file__))
    assert (receipt['task'], receipt['episode_id']) == (TASK, EPISODE)
    assert receipt['canonical_scene_verified'] is True
    assert receipt['environment_policy_actions'] == 0
    assert receipt['formal_episode_written'] is False
    assert receipt['same_input_two_inferences_exact'] is True
    assert receipt['subprocess_exitcode'] == 0
    assert len(receipt['plans']) == 2
    assert receipt['plans'][0]['warmup_ms'] > 0
    assert receipt['plans'][1]['warmup_ms'] == 0
    assert receipt['plans'][0]['warmup_gate_sha256'] == receipt['plans'][1]['warmup_gate_sha256']
    expected_calls = 139 if method == 'restore1_cg' else 138
    for plan in receipt['plans']:
        assert plan['layer_calls'] == expected_calls
        assert plan['method'] == method
        assert plan['mask_sha256'] == receipt['identity']['mask_sha256']
    assert receipt['gate']['passed'] is True
    assert receipt['gate']['actual_eager_calls'] == expected_calls
    assert receipt['gate']['eager_observed_positions'] == 300
    assert receipt['gate']['compiled_replay_exact'] is True
    assert receipt['gate']['mask_sha256'] == receipt['identity']['mask_sha256']
    assert receipt['graph_after_first'] == receipt['graph_after_second']
    for kind in ('action', 'video'):
        graph = receipt['graph_after_second'][kind]
        assert graph['capture_count'] >= 1 and graph['entries'] >= 1
        assert graph['cuda_graph_objects_verified'] is True
        assert graph['allow_capture'] is False
    assert receipt['compiler_counters_after_first'] == receipt['compiler_counters_after_second']
    if require_exit:
        assert read(path.parent / 'EXIT.json')['returncode'] == 0, path.parent / 'EXIT.json'
    assert receipt['evidence_files'], 'Empty evidence file map'
    for filename, digest in receipt['evidence_files'].items():
        assert sha(filename) == digest, filename
    pair = read(receipt['pair_path'])
    assert pair['scene_seed'] == receipt['scene_seed']
    assert sha(receipt['pair_path']) == receipt['pair_sha256']
    return receipt


def check_complete():
    """CPU-only submission gate; return the verified two-arm completion receipt."""
    complete = read(OUTPUT / 'COMPLETE.json')
    assert complete['passed'] is True
    assert complete['manifest_sha256'] == sha(ROOT / 'MANIFEST.json')
    assert complete['preflight_source_sha256'] == sha(Path(__file__))
    assert set(complete['arms']) == set(METHODS)
    for method, record in complete['arms'].items():
        assert Path(record['receipt_path']) == OUTPUT / 'runs' / method / 'PASS.json'
        assert sha(OUTPUT / 'runs' / method / 'EXIT.json') == record['exit_sha256']
        check_arm(method, record['receipt_sha256'])
    return complete


def build_config(common, out):
    assets = common.read(common.BASE / 'BASE_EXECUTION_MANIFEST.json')['assets']['robotwin']
    return dict(policy_name='fastwam_policy', task_name=TASK, task_config='demo_clean',
        ckpt_setting=assets['checkpoint'], seed=42, instruction_type='unseen', eval_num_episodes=1,
        eval_output_dir=str(out), sim_cfg_path=str(common.SMOKE / 'fastwam_source/configs/sim_robotwin.yaml'),
        sim_task='robotwin_uncond_3cam_384_release_1e-4', dataset_stats_path=assets['stats'],
        mixed_precision='bf16', device='cuda', action_horizon=32, replan_steps=8, num_inference_steps=10,
        sigma_shift=5., text_cfg_scale=1., negative_prompt='', rand_device='cpu', tiled=False,
        timing_enabled=True, skip_get_obs_within_replan=False)


def run_evaluator(config_path):
    """Match script execution's import path and restore process state on exit."""
    original_cwd, original_argv, original_path = Path.cwd(), sys.argv[:], sys.path[:]
    simulator = ROOT / 'robotwin_root'
    try:
        os.chdir(simulator)
        # run_path on a Python file does not add its directory as Python's CLI does.
        sys.path.insert(0, str((simulator / 'script').resolve()))
        sys.argv = ['script/eval_policy.py', '--config', str(config_path)]
        return runpy.run_path('script/eval_policy.py', run_name='__main__')
    finally:
        sys.path[:] = original_path
        sys.argv = original_argv
        os.chdir(original_cwd)


def child(method):
    # The worker supplies the exact dependency/PYTHONPATH/CUDA environment.
    # Imports remain inside the child so submit.py can call check_complete on CPU.
    import torch
    import run_common as common
    import sr_adapter as adapter
    from runtime import GraphLoop
    from model_io import counters

    assert Path(common.ROOT).resolve() == ROOT
    assert Path(adapter.__file__).resolve() == ROOT / 'sr_adapter.py'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    out = OUTPUT / 'runs' / method
    os.environ.update(SR_METHOD=method, SR_TASK=TASK, SR_OUTPUT=str(out))
    pair = common.canonical_pair(TASK, EPISODE)
    pair_path = common.pair_path(TASK, EPISODE)
    pair_sha = sha(pair_path)
    formal_path = common.episode_path(TASK, method, EPISODE)
    formal_before = sha(formal_path) if formal_path.exists() else None
    identity = common.schedule_metadata(method)
    state = {'env': None, 'scene_checked': False, 'finished': False, 'actions_attempted': 0,
             'installs': 0, 'infer_entries': 0, 'evidence': None}
    original_install, original_check_scene = adapter.install, adapter.check_scene

    def forbidden_episode(*args, **kwargs):
        raise AssertionError('Preflight must never record an SR episode')

    def no_resume(task, active_method, index):
        assert (task, active_method, index) == (TASK, method, EPISODE)
        # A preflight must run even when a formal record already exists.
        return None

    def check_scene(env, instruction, seed, index, info, setup_rng, existing, policy):
        assert (index, seed, instruction) == (EPISODE, pair['scene_seed'], pair['instruction'])
        assert existing == pair
        state['env'] = env
        original_check_scene(env, instruction, seed, index, info, setup_rng, existing, policy)
        assert env.take_action_cnt == 0
        state['scene_checked'] = True

        def forbidden_action(*args, **kwargs):
            state['actions_attempted'] += 1
            raise AssertionError('Preflight attempted to execute an environment action')

        env.take_action = forbidden_action

    def fingerprint(value):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), device=str(value.device),
                        sha256=hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest())
        if isinstance(value, dict):
            return {str(key): fingerprint(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [fingerprint(item) for item in value]
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise TypeError(f'Unsupported inference-input evidence type: {type(value)}')

    def graph_evidence(policy):
        graphs = {'action': policy.model._audit_runner,
                  'video': policy.model.mot.prefill_video_cache_tensor.graph}
        result = {}
        for name, graph in graphs.items():
            assert isinstance(graph, GraphLoop), (name, type(graph))
            assert graph.entries and all(isinstance(row[1], torch.cuda.CUDAGraph)
                                         for row in graph.entries.values())
            assert not graph.allow_capture
            result[name] = dict(type=f'{type(graph).__module__}.{type(graph).__name__}',
                capture_count=graph.capture_count, entries=len(graph.entries),
                cuda_graph_objects_verified=True, allow_capture=graph.allow_capture)
        return result

    def install(policy):
        state['installs'] += 1
        assert state['installs'] == 1
        original_install(policy)
        installed = policy.model.infer_action
        signature = inspect.signature(installed)

        @functools.wraps(installed)
        def infer_twice(*args, **kwargs):
            state['infer_entries'] += 1
            assert state['infer_entries'] == 1 and state['scene_checked']
            assert policy._sr_episode == EPISODE and policy.planning_calls == 0
            assert not policy._sr_plans and state['env'].take_action_cnt == 0
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            input_before = fingerprint(bound.arguments)
            assert pair['instruction'] in bound.arguments['prompt']
            write(out / 'INPUTS.json', input_before)
            first = installed(*args, **kwargs)['action'].detach().cpu().clone()
            assert len(policy._sr_plans) == 1
            first_graphs = graph_evidence(policy)
            first_runner = policy.model._audit_runner
            first_counters = counters()
            assert fingerprint(bound.arguments) == input_before, 'First inference mutated its inputs'
            second = installed(*args, **kwargs)['action'].detach().cpu().clone()
            assert len(policy._sr_plans) == 2
            second_graphs, second_counters = graph_evidence(policy), counters()
            assert policy.model._audit_runner is first_runner, 'CG runner identity changed'
            assert first_graphs == second_graphs and first_counters == second_counters
            assert fingerprint(bound.arguments) == input_before, 'Second inference mutated its inputs'
            assert first.shape == second.shape == (32, 14)
            assert torch.isfinite(first).all() and torch.isfinite(second).all()
            assert torch.equal(first, second), 'Consecutive same-input actions changed'
            plans = policy._sr_plans
            assert plans[0]['warmup_ms'] > 0 and plans[1]['warmup_ms'] == 0
            assert plans[0]['warmup_gate_path'] == plans[1]['warmup_gate_path']
            gate_path = Path(plans[0]['warmup_gate_path'])
            gate = read(gate_path)
            assert gate['passed'] and gate['compiled_replay_exact']
            assert gate['actual_eager_calls'] == identity['layer_calls']
            assert gate['eager_observed_positions'] == 300
            for record in [*plans, gate]:
                assert all(record[key] == value for key, value in identity.items())
            assert gate['compiled_eager']['max_abs'] <= .25
            assert gate['compiled_eager']['rmse_all32'] <= .02
            assert plans[0]['warmup_gate_sha256'] == plans[1]['warmup_gate_sha256'] == sha(gate_path)
            actions = [action.float().numpy().tolist() for action in (first, second)]
            write(out / 'ACTIONS.json', dict(shape=[32, 14], actions=actions, exact_equal=True))
            for action, plan in zip((first, second), plans):
                assert hashlib.sha256(action.float().numpy().tobytes()).hexdigest() == plan['action_sha256']
            assert state['env'].take_action_cnt == state['actions_attempted'] == 0
            evidence = {str(path): sha(path) for path in (
                out / 'config.json', out / 'INPUTS.json', out / 'ACTIONS.json',
                out / 'episodes' / '0000.plans.jsonl', gate_path, pair_path,
                ROOT / 'sr_adapter.py', ROOT / 'robotwin_root/script/eval_policy.py', Path(__file__))}
            for path, digest in policy._sr_runtime_files.items():
                assert sha(path) == digest
                evidence[path] = digest
            state['evidence'] = dict(passed=True, method=method, identity=identity,
                manifest_sha256=sha(ROOT / 'MANIFEST.json'), preflight_source_sha256=sha(Path(__file__)),
                task=TASK, episode_id=EPISODE, scene_seed=pair['scene_seed'],
                pair_path=str(pair_path), pair_sha256=pair_sha, canonical_scene_verified=True,
                scene_state_restoration=policy._sr_scene_state, environment_policy_actions=0,
                formal_episode_written=False, same_input_two_inferences_exact=True,
                plans=plans, gate=gate, graph_after_first=first_graphs, graph_after_second=second_graphs,
                compiler_counters_after_first=first_counters, compiler_counters_after_second=second_counters,
                evidence_files=evidence, limitation='One real canonical observation, two direct calls; no actions executed. This is backend preflight, not SR or trajectory validation.',
                planning_index_note='Both direct inference calls occur within the first pending planner call; planning_index stays 0.')
            state['finished'] = True
            raise SystemExit(0)

        policy.model.infer_action = infer_twice

    adapter.install, adapter.check_scene = install, check_scene
    adapter.load_episode, adapter.record_episode = no_resume, forbidden_episode
    config_path = out / 'config.json'
    write(config_path, build_config(common, out))
    exitcode = None
    try:
        try:
            run_evaluator(config_path)
        except SystemExit as error:
            exitcode = error.code
            if exitcode != 0 or not state['finished']:
                raise
    finally:
        env = state['env']
        if env is not None:
            process = getattr(env, 'eval_video_ffmpeg', None)
            if process is not None:
                if process.stdin is not None and not process.stdin.closed:
                    process.stdin.close()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            env.close_env()
    assert exitcode == 0 and state['finished'], 'Evaluator returned without completing the probe'
    assert sha(pair_path) == pair_sha, 'Preflight modified the canonical scene'
    assert (sha(formal_path) if formal_path.exists() else None) == formal_before
    assert not list((out / 'episodes').glob('*.json')), 'Unexpected episode result in preflight output'
    assert not list(out.glob('_result_*.txt')), 'Unexpected evaluator SR result'
    receipt = dict(state['evidence'], subprocess_exitcode=exitcode)
    write(out / 'PASS.json', receipt)
    check_arm(method, require_exit=False)
    print('REAL_GPU_PREFLIGHT_ARM_PASS', method, flush=True)


def stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def launch(methods, timeout):
    import run_common as common
    common.verify()
    for method in methods:
        out = OUTPUT / 'runs' / method
        out.mkdir(parents=True, exist_ok=True)
        if (out / 'PASS.json').exists():
            check_arm(method)
            print('REAL_GPU_PREFLIGHT_ARM_ALREADY_PASSED', method, flush=True)
            continue
        assert not (out / 'STARTED.json').exists(), f'Previous preflight attempted: inspect {out}; no automatic retry'
        write(out / 'STARTED.json', dict(method=method, manifest_sha256=sha(ROOT / 'MANIFEST.json'),
                                       parent_pid=os.getpid(), timeout_seconds=timeout))
        start = time.monotonic()
        with (out / 'console.log').open('w') as stream:
            process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--child', method],
                cwd=ROOT, env=dict(os.environ), stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while True:
                    try:
                        code = process.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        elapsed = time.monotonic() - start
                        print('REAL_GPU_PREFLIGHT_PROGRESS', method, round(elapsed), str(out / 'console.log'), flush=True)
                        if elapsed > timeout:
                            raise TimeoutError(f'Preflight timeout for {method}: {elapsed:.0f}s')
            finally:
                stop_process_group(process)
                write(out / 'EXIT.json', dict(returncode=process.returncode, wall_s=time.monotonic() - start))
        assert code == 0, f'{method} GPU preflight failed; inspect {out / "console.log"}'
        check_arm(method)
    if all((OUTPUT / 'runs' / method / 'PASS.json').exists() for method in METHODS):
        arms = {}
        for method in METHODS:
            check_arm(method)
            path = OUTPUT / 'runs' / method / 'PASS.json'
            arms[method] = dict(receipt_path=str(path), receipt_sha256=sha(path),
                                exit_sha256=sha(path.parent / 'EXIT.json'))
        write(OUTPUT / 'COMPLETE.json', dict(passed=True, manifest_sha256=sha(ROOT / 'MANIFEST.json'),
            preflight_source_sha256=sha(Path(__file__)), arms=arms,
            scope='Both fixed repair arms: original RoboTwin adjust_bottle/0 scene, actual adapter install, first and repeated same-prompt CUDA Graph inference, no environment actions or SR episodes.'))
        check_complete()
        print('REAL_GPU_PREFLIGHT_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--arm', choices=METHODS)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--child', choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument('--timeout-seconds', type=int, default=7200)
    args = parser.parse_args()
    assert args.timeout_seconds > 0
    if args.check:
        check_complete()
        print('REAL_GPU_PREFLIGHT_RECEIPTS_VERIFIED', flush=True)
    elif args.child:
        try:
            child(args.child)
        except BaseException as error:
            write(OUTPUT / 'runs' / args.child / 'FAILURE.json',
                  dict(error=repr(error), traceback=traceback.format_exc()))
            raise
    else:
        def terminated(signum, frame):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            raise RuntimeError(f'GPU preflight interrupted by signal {signum}')
        signal.signal(signal.SIGTERM, terminated)
        launch((args.arm,) if args.arm else METHODS, args.timeout_seconds)


if __name__ == '__main__':
    main()
