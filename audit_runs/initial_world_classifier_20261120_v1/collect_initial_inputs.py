"""Capture canonical plan-0 inputs without loading a policy or taking actions.

Run through runtime_env.sh. SAPIEN renders the initial scene and the native
FastWAM preprocessing runs on its original devices (image: CUDA bfloat16;
proprio: CPU float32). No model checkpoint, action inference, or expert rollout
is needed. CASES.json is read-only; its input hashes can be frozen afterwards.
"""
import argparse
from collections import Counter
import fcntl
import gc
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from world_io import input_arrays, read, save_npz, sha, write


ROOT = Path(__file__).resolve().parent
CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def normalized_json(value):
    return json.loads(json.dumps(value, allow_nan=False))


def restore_rng(state, np, torch):
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, (list, tuple)) else value
    random.setstate(tuples(state['python']))
    value = state['numpy']
    np.random.set_state((value[0], np.array(value[1], dtype=np.uint32), *value[2:]))
    torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))


def capture_rng(np, torch):
    value = np.random.get_state()
    return normalized_json(dict(python=random.getstate(),
        numpy=[value[0], value[1].tolist(), *value[2:]],
        torch=torch.get_rng_state().tolist()))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_pair(row):
    assert sha(row['pair_path']) == row['pair_sha256'], 'Source canonical pair changed'
    pair = read(row['pair_path'])
    assert pair['manifest_sha256'] == row['source_pair_manifest_sha256']
    assert pair.get('task', row['task']) == row['task']
    assert int(pair['episode_id']) == int(row['scene_id'])
    assert int(pair['scene_seed']) == int(row['scene_seed'])
    assert row['state_id'] == row['task'] + '_' + row['pair_sha256'][:16]
    assert row.get('perturbation') == pair.get('perturbation')
    assert row['current']['dtypes'] == dict(input_image='torch.bfloat16', proprio='torch.float32')
    return pair


def native_environment_args(task, checkpoint):
    """Same scene kwargs as script/eval_policy.py, with no video writer."""
    import yaml
    from envs import CONFIGS_PATH
    def yaml_read(path):
        with Path(path).open() as stream:
            return yaml.load(stream, Loader=yaml.FullLoader)
    args = yaml_read('task_config/demo_clean.yml')
    args.update(task_name=task, task_config='demo_clean', ckpt_setting=checkpoint,
                policy_name='fastwam_policy', eval_mode=True)
    embodiments = yaml_read(Path(CONFIGS_PATH) / '_embodiment_config.yml')
    cameras = yaml_read(Path(CONFIGS_PATH) / '_camera_config.yml')
    head = cameras[args['camera']['head_camera_type']]
    args.update(head_camera_h=head['h'], head_camera_w=head['w'])
    types = args['embodiment']
    assert len(types) in (1, 3)
    args['left_robot_file'] = embodiments[types[0]]['file_path']
    args['right_robot_file'] = embodiments[types[0] if len(types) == 1 else types[1]]['file_path']
    args['dual_arm_embodied'] = len(types) == 1
    if len(types) == 3:
        args['embodiment_dis'] = types[2]
    for side in ('left', 'right'):
        args[side + '_embodiment_config'] = yaml_read(Path(args[side + '_robot_file']) / 'config.yml')
    # eval_video_save_dir changes only video output; leave it absent so get_obs
    # does not require an ffmpeg subprocess.
    args.pop('eval_video_save_dir', None)
    return args


class InitialReplay:
    def __init__(self, root):
        import numpy as np
        import torch
        self.np, self.torch = np, torch
        assert torch.cuda.is_available(), 'Native image preprocessing requires CUDA'
        torch.set_num_threads(8)
        self.root = root
        self._env = None
        self._env_task = None
        self._scene_open = False
        robotwin = root / 'robotwin_root'
        os.chdir(robotwin)
        for folder in (robotwin, robotwin / 'policy', robotwin / 'description/utils'):
            sys.path.insert(0, str(folder))
        # deploy_policy imports processor code but constructs the large model
        # only in __init__/get_model; neither entry point is called here.
        from fastwam_policy import deploy_policy as dp
        assets_path = root.parent / 'action_residual_acs_20261019_v1/BASE_EXECUTION_MANIFEST.json'
        self.assets = read(assets_path)['assets']['robotwin']
        assert sha(self.assets['stats']) == self.assets['stats_sha']
        cfg_path = dp.PROJECT_ROOT / 'configs/sim_robotwin.yaml'
        cfg = dp._compose_sim_cfg(str(cfg_path), None, 'robotwin_uncond_3cam_384_release_1e-4')
        processor = dp.instantiate(cfg.data.train.processor).eval()
        processor.set_normalizer_from_stats(dp.load_dataset_stats_from_json(self.assets['stats']))
        self.policy = dp.WorldActionRobotWinPolicy.__new__(dp.WorldActionRobotWinPolicy)
        self.policy.processor = processor
        self.policy.model = SimpleNamespace(device='cuda', torch_dtype=torch.bfloat16)
        self.default_prompt = dp.DEFAULT_PROMPT
        self.scene_state = load_module('initial_replay_scene_state', root / 'scene_state.py')
        self.provenance = dict(collector_path=str(Path(__file__).resolve()), collector_sha256=sha(__file__),
            native_deploy_path=str(Path(dp.__file__).resolve()), native_deploy_sha256=sha(dp.__file__),
            dataset_stats_path=self.assets['stats'], dataset_stats_sha256=self.assets['stats_sha'],
            task_config_path=str((robotwin / 'task_config/demo_clean.yml').resolve()),
            task_config_sha256=sha(robotwin / 'task_config/demo_clean.yml'),
            scene_state_sha256=sha(root / 'scene_state.py'), torch=torch.__version__,
            image_device='cuda', image_dtype='torch.bfloat16', proprio_dtype='torch.float32',
            environment_reuse='One current task environment; native robot.reset retains its planners',
            model_loaded=False, action_blocks=0, policy_actions=0)

    def release_environment(self):
        """Discard a closed task environment, including its CUDA planners."""
        assert not self._scene_open, 'Close the native scene before discarding its environment'
        if self._env is not None:
            self.torch.cuda.synchronize()
            self._env = None
            self._env_task = None
            gc.collect()
            # Only release unreferenced allocations at a task boundary. Never
            # invalidate the current task's live planner/graph allocations.
            self.torch.cuda.empty_cache()

    def environment(self, task):
        if self._env_task != task:
            self.release_environment()
            module = importlib.import_module('envs.' + task)
            self._env = getattr(module, task)()
            self._env_task = task
            self._env.suc = 0
            self._env.test_num = 0
        return self._env

    def raw_scene(self, env, observation):
        arrays = {camera: observation['observation'][camera]['rgb'] for camera in CAMERAS}
        arrays['proprio'] = observation['joint_action']['vector']
        hashes = {key: hashlib.sha256(self.np.ascontiguousarray(value).tobytes()).hexdigest()
                  for key, value in arrays.items()}
        actors = [dict(name=actor.get_name(), p=actor.get_pose().p.tolist(),
                       q=actor.get_pose().q.tolist()) for actor in env.scene.get_all_actors()]
        return hashes, actors

    def capture(self, row):
        pair = validate_pair(row)
        # Native evaluation keeps one task instance across scenes. setup_demo
        # then uses robot.reset rather than warming four new MotionGen graphs.
        env = self.environment(row['task'])
        args = native_environment_args(row['task'], self.assets['checkpoint'])
        if pair.get('perturbation') is not None:
            path = self.root.parent / 'stage_timing_shift_20261118_v1/scene_perturbation.py'
            perturb = load_module('initial_replay_perturbation', path)
            perturb.install_scene_perturbation(env, row['task'], {'perturbation': pair['perturbation']})
        elif hasattr(env, '_sr_perturbation_state'):
            env.load_actors = env.load_actors.__wrapped__
            del env._sr_perturbation_state
            env._sr_initial_perturbation = None
        restore_rng(pair['setup_rng'], self.np, self.torch)
        assert capture_rng(self.np, self.torch) == pair['setup_rng']
        self._scene_open = True
        try:
            env.setup_demo(now_ep_num=int(row['scene_id']), seed=int(row['scene_seed']),
                           is_test=True, **args)
            env.set_instruction(instruction=pair['instruction'])
            restored = self.scene_state.restore_native_state(row['task'], env, pair['episode_info'])
            # The rollout adapter checks get_obs once, then the evaluation loop
            # obtains the observation passed to its first policy call.
            hashes, actors = self.raw_scene(env, env.get_obs())
            assert hashes == pair['hashes'], ('Canonical RGB/proprio mismatch', row['state_id'], hashes)
            assert actors == pair['actors'], ('Canonical actor pose mismatch', row['state_id'])
            restore_rng(pair['rollout_rng'], self.np, self.torch)
            assert capture_rng(self.np, self.torch) == pair['rollout_rng']
            observation = env.get_obs()
            inference_hashes, inference_actors = self.raw_scene(env, observation)
            assert inference_hashes == hashes and inference_actors == actors, 'Initial observation changed before inference'
            with self.torch.no_grad():
                image = self.policy._build_robotwin_image_tensor(observation)
                state = self.np.asarray(observation['joint_action']['vector'], dtype=self.np.float32)
                proprio = self.policy._normalize_state(state)
            assert image.dtype == self.torch.bfloat16 and proprio.dtype == self.torch.float32
            image = image.detach().float().cpu().numpy().copy()
            proprio = proprio.detach().float().cpu().numpy().copy()
            assert image.shape == (1, 3, 384, 320) and proprio.shape == (1, 14)
            assert self.np.isfinite(image).all() and self.np.isfinite(proprio).all()
            prompt = self.default_prompt.format(task=pair['instruction'])
            assert env.take_action_cnt == 0, 'Collector must execute zero policy actions'
            digest = hashlib.sha256(image.tobytes() + proprio.tobytes() + prompt.encode()).hexdigest()
            values = dict(input_image=image, proprio=proprio, prompt=prompt, seed=42)
            checks = dict(canonical_scene_verified=True, canonical_raw_hashes=hashes,
                canonical_actors_sha256=hashlib.sha256(json.dumps(actors, sort_keys=True).encode()).hexdigest(),
                second_observation_identical=True, setup_rng_verified=True, rollout_rng_verified=True,
                native_state_restoration=restored, policy_actions=0, action_blocks=0,
                input_sha256=digest, derived_input_sha256=digest)
            return values, checks
        finally:
            try:
                env.close_env(clear_cache=True)
            finally:
                self._scene_open = False


def receipt_base(row):
    return dict(state_id=row['state_id'], scene_key=row['scene_key'], task=row['task'],
        scene_id=row['scene_id'], scene_seed=row['scene_seed'], source_pair_path=row['pair_path'],
        source_pair_sha256=row['pair_sha256'], source_pair_manifest_sha256=row['source_pair_manifest_sha256'])


def resumed_receipt(root, row):
    path = root / 'inputs' / (row['state_id'] + '.json')
    if not path.exists():
        return None
    receipt = read(path)
    assert all(receipt[key] == value for key, value in receipt_base(row).items()), path
    record = dict(row['current'], sha256=receipt['npz_sha256'], input_sha256=receipt['input_sha256'])
    assert receipt['npz_path'] == record['path']
    input_arrays(record)
    return receipt


def run(options):
    root = options.root.resolve()
    cases = read(root / 'CASES.json')
    rows = [row for row in cases['rows'] if options.task == 'all' or row['task'] == options.task]
    assert rows, 'No matching canonical scenes'
    for row in rows:
        validate_pair(row)
    # A saved rollout input is the strongest preprocessing reference. Verify it
    # before accepting newly rendered inputs from this implementation.
    reuse = [row for row in rows if row.get('reuse_input')]
    reusable_checks = sorted(reuse, key=lambda row: (row.get('perturbation') is not None, row['state_id']))[:options.verify_reused]
    checked_ids = {row['state_id'] for row in reusable_checks}
    ordered = reusable_checks + [row for row in rows if row['state_id'] not in checked_ids]
    if options.max_scenes is not None:
        ordered = ordered[:options.max_scenes]
    counts = Counter()
    replay = None
    done = []
    started = time.monotonic()
    for index, row in enumerate(ordered):
        previous = resumed_receipt(root, row)
        must_verify = row['state_id'] in checked_ids
        if previous is not None and (not must_verify or previous.get('matches_saved_rollout_input') is True):
            receipt = previous
            status = 'resumed'
        elif row.get('reuse_input') and not must_verify:
            _, _, _, _, digest = input_arrays(row['current'])
            receipt = dict(**receipt_base(row), mode='reuse_saved_rollout_input',
                npz_path=row['current']['path'], npz_sha256=row['current']['sha256'],
                input_sha256=digest, derived_input_sha256=digest,
                canonical_scene_verified=False, canonical_check='Source pair and recorded initial-input hashes only; no rerender',
                policy_actions=0, action_blocks=0, model_loaded=False, current=row['current'])
            status = 'reused'
        else:
            if replay is None:
                replay = InitialReplay(root)
            print('INITIAL_INPUT_START', index + 1, len(ordered), row['state_id'], flush=True)
            values, checks = replay.capture(row)
            if row.get('reuse_input'):
                image, proprio, prompt, seed, digest = input_arrays(row['current'])
                assert replay.np.array_equal(values['input_image'], image), 'Native image preprocessing differs from recorded rollout'
                assert replay.np.array_equal(values['proprio'], proprio), 'Native proprio differs from recorded rollout'
                assert values['prompt'] == prompt and values['seed'] == seed
                assert checks['input_sha256'] == digest
                checks['matches_saved_rollout_input'] = True
                status = 'verified_reuse'
            else:
                destination = Path(row['current']['path'])
                assert destination == root / 'inputs' / (row['state_id'] + '.npz'), 'Only new-root input files may be written'
                save_npz(destination, values)
                status = 'collected'
            digest = sha(row['current']['path'])
            if row['current'].get('sha256') is not None:
                assert digest == row['current']['sha256']
            receipt = dict(**receipt_base(row), **checks, mode=status,
                npz_path=row['current']['path'], npz_sha256=digest,
                current=dict(row['current'], sha256=digest, input_sha256=checks['input_sha256']),
                preprocessing=replay.provenance)
        write(root / 'inputs' / (row['state_id'] + '.json'), receipt)
        done.append(row['state_id'])
        counts[status] += 1
        progress = dict(task=options.task, selected=len(rows), requested=len(ordered), completed=len(done),
            counts=dict(counts), last_state_id=row['state_id'], elapsed_s=time.monotonic()-started,
            cases_sha256=sha(root / 'CASES.json'), policy_actions=0, action_blocks=0, model_loaded=False)
        write(root / 'jobs/INITIAL_INPUT_PROGRESS.json', progress)
        print('INITIAL_INPUT_DONE', len(done), len(ordered), status, row['state_id'], flush=True)
    write(root / 'inputs/receipt.json', dict(**progress, state_ids=done,
        all_selected_complete=len(done) == len(rows), verified_reused_state_ids=[
            row['state_id'] for row in reusable_checks
            if (root / 'inputs' / (row['state_id'] + '.json')).exists()
            and read(root / 'inputs' / (row['state_id'] + '.json')).get('matches_saved_rollout_input')]))
    if replay is not None:
        replay.release_environment()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--task', default='all')
    parser.add_argument('--verify-reused', type=int, default=1,
        help='Rerender this many saved plan-0 inputs and demand exact equality (default: 1)')
    parser.add_argument('--max-scenes', type=int, help='Limit a smoke run, including reused scenes')
    options = parser.parse_args()
    assert options.verify_reused >= 0
    assert options.max_scenes is None or options.max_scenes > 0
    root = options.root.resolve()
    (root / 'jobs').mkdir(parents=True, exist_ok=True)
    with (root / 'jobs/initial_inputs.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options)


if __name__ == '__main__':
    main()
