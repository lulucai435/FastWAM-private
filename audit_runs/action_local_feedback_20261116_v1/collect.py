"""Replay one actual source candidate from a matched recorded common prefix."""
import argparse
import importlib
from pathlib import Path
import time
import traceback

import numpy as np
from replay_support import (read, write, sha, source_bundle, prepare_imports, native_environment_config,
                            native_processor, restore_rng, canonical_observation,
                            compare_observation, execute_chunk, array_sha)

ROOT = Path(__file__).resolve().parent


def verify(cases_path, preflight=False):
    manifest_path = ROOT / 'MANIFEST.json'
    if preflight and not manifest_path.exists():
        # An explicitly marked runtime check never executes a candidate or
        # produces a candidate COMPLETE record. Normal runs require the seal.
        return None
    manifest = read(manifest_path)['files']
    for path in (Path(__file__).resolve(), ROOT / 'replay_support.py', ROOT / 'telemetry.py', Path(cases_path).resolve()):
        expected = manifest.get(str(path))
        if expected is None or sha(path) != expected:
            raise RuntimeError(('Unsealed collector dependency', str(path)))
    return manifest


def collect(cases_path, state_id, arm, output, preflight=False):
    import torch
    from telemetry import TelemetryRecorder
    output = Path(output).resolve()
    if (output / 'COMPLETE.json').exists() or (output / 'RUNNING.json').exists():
        raise RuntimeError('Use a new output directory for each independent process/repetition')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    manifest = verify(cases_path, preflight)
    document = read(cases_path)
    matches = [row for row in document['rows'] if row['state_id'] == state_id]
    if len(matches) != 1:
        raise ValueError('Unknown or duplicate state_id')
    case = matches[0]
    bundle = source_bundle(case)
    for path, expected in bundle['source_files'].items():
        if (manifest is not None and manifest.get(path) != expected) or document['source_files'].get(path) != expected:
            raise RuntimeError(('Replay source not pinned by case+manifest', path))
    write(output / 'RUNNING.json', dict(state_id=state_id, arm=arm, started_unix=time.time(),
                                      preflight=preflight,
                                      manifest_sha256=sha(ROOT/'MANIFEST.json') if manifest is not None else None,
                                      collector_sha256=sha(__file__), support_sha256=sha(ROOT/'replay_support.py')))
    prepare_imports(bundle['robotwin_root'])
    torch.set_num_threads(8)
    config = bundle['configs'][arm]
    args = native_environment_config(config, bundle['robotwin_root'])
    policy, prompt_format = native_processor(config)
    task_class = getattr(importlib.import_module('envs.' + case['task']), case['task'])
    env = task_class()
    env.suc = 0
    env.test_num = 0
    recorder = None
    stage = 'setup'
    try:
        restore_rng(bundle['pair']['setup_rng'])
        env.setup_demo(now_ep_num=case['scene'], seed=case['scene_seed'], is_test=True, **args)
        env.set_instruction(instruction=bundle['pair']['instruction'])
        canonical = canonical_observation(env, bundle['pair'])
        write(output/'CANONICAL_CHECK.json', canonical)
        restore_rng(bundle['pair']['rollout_rng'])
        recorder = TelemetryRecorder(env, case['task'], output)
        checks = []
        with recorder:
            stage = 'prefix'
            for source in bundle['prefix']:
                if env.eval_success or env.take_action_cnt >= env.step_lim:
                    raise RuntimeError('Recorded common prefix terminated before branch state')
                observation = env.get_obs()
                check = compare_observation(policy, observation, prompt_format, bundle['pair']['instruction'], source['input_path'])
                check.update(plan_index=source['plan_index'], phase='prefix', budget=source['budget'])
                checks.append(check)
                denormalized = policy._denormalize_action(torch.from_numpy(source['action']))[0]
                result = execute_chunk(env, recorder, denormalized[:8], source['plan_index'], 'prefix', observation)
                if result['executed_actions'] != 8:
                    raise RuntimeError(('Prefix was not fully executed', source['plan_index'], result))
            stage = 'branch_input'
            if env.eval_success or env.take_action_cnt >= env.step_lim:
                raise RuntimeError('Cannot execute candidate in terminal state')
            observation = env.get_obs()
            for source_arm in ('low', 'high'):
                check = compare_observation(policy, observation, prompt_format, bundle['pair']['instruction'], case[source_arm]['input_path'])
                check.update(plan_index=case['index'], phase='candidate', source_arm=source_arm)
                checks.append(check)
            before = recorder.snapshot()
            write(output/'PRESTATE.json', before)
            write(output/'OBSERVATION_CHECKS.json', checks)
            if not preflight:
                normalized = bundle['candidates'][arm]
                denormalized = policy._denormalize_action(torch.from_numpy(normalized))[0]
                np.savez_compressed(output/'ACTIONS.npz', normalized=normalized, denormalized=denormalized,
                                    executed_prefix=denormalized[:8])
                stage = 'candidate'
                execution = execute_chunk(env, recorder, denormalized[:8], case['index'], 'candidate', observation)
                after = recorder.snapshot()
                write(output/'POSTSTATE.json', after)
        recorder.finish()
        if preflight:
            write(output/'PREFLIGHT_COMPLETE.json', dict(status='source_prefix_preflight_complete',
                state_id=state_id, arm=arm, prefix_plans=case['index'], candidate_actions_executed=0,
                prestate_sha256=sha(output/'PRESTATE.json'),
                observation_checks_sha256=sha(output/'OBSERVATION_CHECKS.json'),
                collector_sha256=sha(__file__), support_sha256=sha(ROOT/'replay_support.py'),
                wall_seconds=time.monotonic()-started))
            print('LOCAL_FEEDBACK_PREFLIGHT_COMPLETE', state_id, flush=True)
            return
        write(output/'COMPLETE.json', dict(status='source_candidate8_physical_replay_complete', state_id=state_id,
            task=case['task'], scene=case['scene'], scene_seed=case['scene_seed'], plan_index=case['index'],
            arm=arm, candidate_budget=case[arm]['budget'], requested_actions=8, execution=execution,
            prefix_plans=case['index'], prefix_budget_sequence=[p['budget'] for p in bundle['prefix']],
            missing_optional_high_prefix_npz=bundle['missing_optional_prefix_npz'],
            source_action_sha256=array_sha(normalized), denormalized_action_sha256=array_sha(denormalized),
            source_files=bundle['source_files'], source_cases_sha256=sha(cases_path), manifest_sha256=sha(ROOT/'MANIFEST.json'),
            prestate_sha256=sha(output/'PRESTATE.json'), poststate_sha256=sha(output/'POSTSTATE.json'),
            observation_checks_sha256=sha(output/'OBSERVATION_CHECKS.json'),
            no_new_policy_inference=True, no_full_rollout_continuation=True, post_window_settle_steps=0,
            wall_seconds=time.monotonic()-started))
        print('LOCAL_FEEDBACK_COMPLETE', state_id, arm, execution, flush=True)
    except BaseException as error:
        if recorder is not None:
            try:
                write(output/'PARTIAL_STATE.json', recorder.snapshot())
                recorder.finish()
            except BaseException as snapshot_error:
                write(output/'PARTIAL_CAPTURE_ERROR.json', dict(error=repr(snapshot_error)))
        write(output/'FAILURE.json', dict(stage=stage, state_id=state_id, arm=arm, error=repr(error),
                                         traceback=traceback.format_exc(), wall_seconds=time.monotonic()-started))
        raise
    finally:
        if hasattr(env, 'scene'):
            env.close_env()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', type=Path, default=ROOT/'SOURCE_CASES.json')
    parser.add_argument('--state-id', required=True)
    parser.add_argument('--arm', choices=('low', 'high'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true', help='Replay only prefix; never execute current candidate')
    options = parser.parse_args()
    options.cases = options.cases.resolve()
    try:
        collect(options.cases, options.state_id, options.arm, options.output, options.preflight)
    except BaseException as error:
        failure = options.output.resolve()/'FAILURE.json'
        if not failure.exists():
            write(failure, dict(stage='before_environment', error=repr(error), traceback=traceback.format_exc()))
        raise
