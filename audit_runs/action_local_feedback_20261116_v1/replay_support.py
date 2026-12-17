"""Recorded-action replay helpers, with no policy model construction."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def action_array(value):
    action = np.asarray(value, dtype=np.float32)
    if action.shape != (32, 14) or not np.isfinite(action).all():
        raise ValueError(('Expected actual normalized32x14 action', action.shape))
    return action


def capture_rng():
    import torch
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=[state[0], state[1].tolist(), state[2], state[3], state[4]],
                torch=torch.get_rng_state().tolist())


def restore_rng(state):
    import torch
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, (list, tuple)) else value
    random.setstate(tuples(state['python']))
    value = state['numpy']
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), value[2], value[3], value[4]))
    torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))


def source_bundle(case):
    """Read and authenticate both branches and the shared recorded prefix."""
    if case['task'] not in ('handover_block', 'hanging_mug') or case['index'] < 1:
        raise ValueError('This collector is limited to history states of two tasks')
    index = case['index']
    episodes, configs, files, prefixes, candidates = {}, {}, {}, {}, {}
    missing_optional_prefix_npz = []
    for arm in ('low', 'high'):
        source = case[arm]
        episode_path = Path(source['episode_path'])
        if sha(episode_path) != source['episode_sha256']:
            raise ValueError(('Source episode changed', arm))
        files[str(episode_path)] = source['episode_sha256']
        episode = read(episode_path)
        if episode['task'] != case['task'] or episode['scene_seed'] != case['scene_seed']:
            raise ValueError(('Wrong scene binding', arm))
        if (episode['H'], episode['N'], episode['replan_steps']) != (32, 10, 8):
            raise ValueError('Unsupported original rollout settings')
        if episode.get('scene_state_restoration', {}) != {}:
            raise ValueError('Unexpected unimplemented native Python state restoration')
        config_path = episode_path.parent.parent / 'config.json'
        config = read(config_path)
        if config['task_name'] != case['task'] or config['task_config'] != 'demo_clean':
            raise ValueError('Unexpected native task configuration')
        if config.get('skip_get_obs_within_replan', False):
            raise ValueError('Collector requires original get_obs cadence on every action')
        if (config['action_horizon'], config['replan_steps'], config['mixed_precision']) != (32, 8, 'bf16'):
            raise ValueError('Unexpected source deployment configuration')
        configs[arm] = config
        files[str(config_path)] = sha(config_path)
        files[episode['pair_path']] = episode['pair_sha256']
        if sha(episode['pair_path']) != episode['pair_sha256']:
            raise ValueError('Canonical pair changed')
        episodes[arm] = episode
        prefix = []
        for j, plan in enumerate(episode['plans'][:index + 1]):
            if plan['planning_index'] != j:
                raise ValueError('Unordered source plans')
            path = Path(plan['inputs_path']) if 'inputs_path' in plan else None
            action = action_array(plan['action'])
            payload = plan['input_sha256']
            if array_sha(action) != plan['action_sha256']:
                raise ValueError('Recorded actual executed action hash mismatch')
            if path is not None and path.exists():
                if sha(path) != plan['inputs_sha256']:
                    raise ValueError(('Source NPZ changed', str(path)))
                files[str(path)] = plan['inputs_sha256']
                with np.load(path, allow_pickle=False) as data:
                    if not np.array_equal(action_array(data['action']), action):
                        raise ValueError('NPZ action and recorded actual executed action disagree')
                    actual_payload = hashlib.sha256(data['input_image'].tobytes()+data['proprio'].tobytes()+str(data['prompt'].item()).encode()).hexdigest()
                    if actual_payload != payload:
                        raise ValueError('Source model input payload changed')
            elif arm == 'high' and j < index:
                # Some historical high-prefix NPZs were not retained. Their
                # episode still authenticates full actions and input hashes;
                # below these must exactly match the available low-prefix NPZ.
                missing_optional_prefix_npz.append(dict(arm=arm, plan_index=j, path=str(path),
                    recorded_file_sha256=plan.get('inputs_sha256'), payload_sha256=payload,
                    action_sha256=plan['action_sha256']))
            else:
                raise FileNotFoundError(('Required source NPZ missing', str(path)))
            if j < index:
                prefix.append(dict(plan_index=j, action=action, input_path=str(path),
                                   input_sha256=plan.get('inputs_sha256'), payload_sha256=payload,
                                   budget=plan['budget'], action_sha256=plan['action_sha256']))
            else:
                if str(path) != source['input_path'] or plan['inputs_sha256'] != source['input_sha256']:
                    raise ValueError('Current candidate source mismatch')
                if array_sha(action) != source['action_sha256'] or not np.array_equal(action, action_array(source['action'])):
                    raise ValueError('Case candidate differs from actual source')
                candidates[arm] = action
        if len(prefix) != index or arm not in candidates:
            raise ValueError('Missing prefix/candidate plan')
        prefixes[arm] = prefix
    if episodes['low']['pair_path'] != episodes['high']['pair_path']:
        raise ValueError('Candidates do not share canonical scene')
    for low, high in zip(prefixes['low'], prefixes['high']):
        if low['budget'] != high['budget'] or low['payload_sha256'] != high['payload_sha256'] or not np.array_equal(low['action'], high['action']):
            raise ValueError('Candidate branches do not have identical recorded input/action prefix')
    for key in ('task_name', 'task_config', 'sim_cfg_path', 'sim_task', 'dataset_stats_path', 'replan_steps'):
        if configs['low'][key] != configs['high'][key]:
            raise ValueError(('Source configuration differs between candidates', key))
    low_path = Path(case['low']['episode_path'])
    robotwin_root = low_path.parents[4] / 'robotwin_root'
    pair = read(episodes['low']['pair_path'])
    if pair['episode_id'] != case['scene'] or pair['scene_seed'] != case['scene_seed']:
        raise ValueError('Canonical pair identity mismatch')
    return dict(episodes=episodes, configs=configs, prefix=prefixes['low'], candidates=candidates,
                pair=pair, source_files=files, robotwin_root=robotwin_root,
                missing_optional_prefix_npz=missing_optional_prefix_npz)


def prepare_imports(robotwin_root):
    """Native RoboTwin uses relative paths; preserve its original working dir."""
    root = Path(robotwin_root)
    os.chdir(root)
    for path in (root, root / 'policy', root / 'description/utils'):
        sys.path.insert(0, str(path))


def native_environment_config(config, robotwin_root):
    """Mirror eval_policy.main task/embodiment expansion; omit video encoding only."""
    import yaml
    from envs import CONFIGS_PATH
    root = Path(robotwin_root)
    def yaml_read(path):
        return yaml.load(Path(path).read_text(), Loader=yaml.FullLoader)
    args = yaml_read(root / 'task_config' / (config['task_config'] + '.yml'))
    args.update(task_name=config['task_name'], task_config=config['task_config'],
                ckpt_setting=config['ckpt_setting'], policy_name='fastwam_policy', eval_mode=True)
    embodiments = yaml_read(Path(CONFIGS_PATH) / '_embodiment_config.yml')
    cameras = yaml_read(Path(CONFIGS_PATH) / '_camera_config.yml')
    head = cameras[args['camera']['head_camera_type']]
    args.update(head_camera_h=head['h'], head_camera_w=head['w'])
    types = args['embodiment']
    if len(types) == 1:
        args.update(left_robot_file=embodiments[types[0]]['file_path'],
                    right_robot_file=embodiments[types[0]]['file_path'], dual_arm_embodied=True)
    elif len(types) == 3:
        args.update(left_robot_file=embodiments[types[0]]['file_path'],
                    right_robot_file=embodiments[types[1]]['file_path'], embodiment_dis=types[2], dual_arm_embodied=False)
    else:
        raise ValueError('Unsupported native embodiment')
    for side in ('left', 'right'):
        args[side + '_embodiment_config'] = yaml_read(Path(args[side + '_robot_file']) / 'config.yml')
    # ffmpeg only consumes arrays; get_obs/_update_render cadence is retained.
    args['eval_video_save_dir'] = None
    return args


def native_processor(config):
    """Build just the frozen native processor, not WAM or its checkpoint."""
    import torch
    from hydra.utils import instantiate
    native = importlib.import_module('fastwam_policy.deploy_policy')
    cfg = native._compose_sim_cfg(config['sim_cfg_path'], None, config['sim_task'])
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(native.load_dataset_stats_from_json(config['dataset_stats_path']))
    policy = native.WorldActionRobotWinPolicy.__new__(native.WorldActionRobotWinPolicy)
    policy.processor = processor
    # Match original image preprocessing device/arithmetic; no network forward.
    policy.model = SimpleNamespace(device='cuda', torch_dtype=torch.bfloat16)
    return policy, native.DEFAULT_PROMPT


def canonical_observation(env, pair):
    observation = env.get_obs()
    arrays = {key: observation['observation'][key]['rgb'] for key in ('head_camera', 'left_camera', 'right_camera')}
    arrays['proprio'] = observation['joint_action']['vector']
    hashes = {key: array_sha(value) for key, value in arrays.items()}
    actors = [dict(name=actor.get_name(), p=actor.get_pose().p.tolist(), q=actor.get_pose().q.tolist())
              for actor in env.scene.get_all_actors()]
    if hashes != pair['hashes'] or actors != pair['actors']:
        raise ValueError(('Canonical initial scene mismatch', dict(hashes=hashes, expected=pair['hashes'], actors_match=actors == pair['actors'])))
    return dict(hashes=hashes, actors=actors, exact=True)


def compare_observation(policy, observation, prompt_format, instruction, source_path):
    image = policy._build_robotwin_image_tensor(observation).detach().float().cpu().numpy()
    state = np.asarray(observation['joint_action']['vector'], dtype=np.float32)
    proprio = policy._normalize_state(state).detach().float().cpu().numpy()
    prompt = prompt_format.format(task=instruction)
    with np.load(source_path, allow_pickle=False) as data:
        image_match = np.array_equal(image, data['input_image'])
        proprio_match = np.array_equal(proprio, data['proprio'])
        prompt_match = prompt == str(data['prompt'].item())
        result = dict(source_path=str(source_path), image_exact=bool(image_match), proprio_exact=bool(proprio_match), prompt_exact=prompt_match,
                      image_max_abs=float(np.max(np.abs(image-data['input_image']))),
                      proprio_max_abs=float(np.max(np.abs(proprio-data['proprio']))),
                      image_sha256=array_sha(image), proprio_sha256=array_sha(proprio),
                      raw_proprio=state.tolist())
    if not (image_match and proprio_match and prompt_match):
        raise ValueError(('Recorded plan input mismatch', result))
    return result


def execute_chunk(env, recorder, actions, plan_index, phase, first_observation=None):
    """Exactly native get_obs-before-action cadence; stop if native task stops."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != (8, 14) or not np.isfinite(actions).all():
        raise ValueError('Need exactly8 denormalized candidate actions')
    executed = 0
    for index, action in enumerate(actions):
        if env.eval_success or env.take_action_cnt >= env.step_lim:
            break
        if index or first_observation is None:
            env.get_obs()
        before = env.take_action_cnt
        recorder.begin_action(plan_index, index, phase=phase)
        try:
            env.take_action(action, action_type='qpos')
        except BaseException as error:
            recorder.end_action(error=error)
            raise
        else:
            recorder.end_action()
        executed += int(env.take_action_cnt > before)
    return dict(requested_actions=8, executed_actions=executed,
                native_success=bool(env.eval_success), native_step_limit_reached=bool(env.take_action_cnt >= env.step_lim))
