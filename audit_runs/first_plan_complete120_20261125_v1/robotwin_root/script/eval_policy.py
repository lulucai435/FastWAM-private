import sys
import os
import subprocess

sys.path.append("./")
sys.path.append(f"./policy")
sys.path.append("./description/utils")
from envs import CONFIGS_PATH

import numpy as np
from pathlib import Path
from collections import deque
import traceback

import yaml
from datetime import datetime
import importlib
import argparse
import pdb


current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def eval_function_decorator(policy_name, model_name):
    try:
        policy_model = importlib.import_module(policy_name)
        return getattr(policy_model, model_name)
    except ImportError as e:
        raise e

def get_camera_config(camera_type):
    camera_config_path = os.path.join(parent_directory, "../task_config/_camera_config.yml")

    assert os.path.isfile(camera_config_path), "task config file is missing"

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def get_eval_video_size(args):
    head_camera_cfg = get_camera_config(args["camera"]["head_camera_type"])
    video_w = int(head_camera_cfg["w"])
    video_h = int(head_camera_cfg["h"])

    if args["camera"].get("collect_wrist_camera", False):
        wrist_camera_cfg = get_camera_config(args["camera"]["wrist_camera_type"])
        wrist_w = int(wrist_camera_cfg["w"])
        wrist_h = int(wrist_camera_cfg["h"])
        video_w = max(video_w, wrist_w * 2)
        video_h = video_h + wrist_h

    return f"{video_w}x{video_h}"


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    return bool(value)


def _result_suffix_from_task_config(task_config):
    if task_config == "demo_clean":
        return "clean"
    if task_config == "demo_randomized":
        return "random"
    raise ValueError(
        f"Unsupported `task_config` for fixed result naming: {task_config}. "
        "Expected one of: ['demo_clean', 'demo_randomized']."
    )


def main(usr_args):
    eval_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    # checkpoint_num = usr_args['checkpoint_num']
    policy_name = usr_args["policy_name"]
    instruction_type = usr_args["instruction_type"]
    skip_get_obs_within_replan = parse_bool(usr_args.get("skip_get_obs_within_replan", False))
    eval_num_episodes = int(usr_args.get("eval_num_episodes", 100))
    if eval_num_episodes <= 0:
        raise ValueError(f"`eval_num_episodes` must be > 0, got: {eval_num_episodes}")
    eval_output_dir = usr_args.get("eval_output_dir")
    save_dir = None
    video_save_dir = None
    video_size = None

    get_model = eval_function_decorator(policy_name, "get_model")

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "embodiment items should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    if eval_output_dir is not None and str(eval_output_dir).strip() != "":
        save_dir = Path(str(eval_output_dir))
    else:
        save_dir = Path(f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}/{eval_ts}")
    save_dir.mkdir(parents=True, exist_ok=True)

    if args["eval_video_log"]:
        video_save_dir = save_dir
        video_size = get_eval_video_size(args)
        video_save_dir.mkdir(parents=True, exist_ok=True)
        args["eval_video_save_dir"] = video_save_dir

    # output camera config
    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = usr_args["seed"]

    from common import protocol
    st_seed = protocol()['task_seed_starts'][task_name]
    suc_nums = []
    test_num = eval_num_episodes
    topk = 1

    assert os.environ['SR_METHOD'] == 'search'
    model = get_model(usr_args)
    from sr_adapter import seed_scene
    seed_scene()
    st_seed, suc_num = eval_policy(task_name,
                                   TASK_ENV,
                                   args,
                                   model,
                                   st_seed,
                                   test_num=test_num,
                                   video_size=video_size,
                                   instruction_type=instruction_type,
                                   skip_get_obs_within_replan=skip_get_obs_within_replan)
    suc_nums.append(suc_num)

    topk_success_rate = sorted(suc_nums, reverse=True)[:topk]

    result_suffix = _result_suffix_from_task_config(task_config)
    file_path = os.path.join(save_dir, f"_result_{result_suffix}_{os.environ['SR_CASE_PHASE']}.txt")
    with open(file_path, "w") as file:
        file.write(f"Timestamp: {eval_ts}\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        # file.write(str(task_reward) + '\n')
        file.write(f"Completed windows: {test_num}\nSuccessful windows: {sum(suc_nums)}\n")
        file.write("Repeated windows on outcome-selected development scenes; not independent-scene SR.\n")

    print(f"Data has been saved to {file_path}")
    # return task_reward


def eval_policy(task_name,
                TASK_ENV,
                args,
                model,
                st_seed,
                test_num=None,
                video_size=None,
                instruction_type=None,
                skip_get_obs_within_replan=False):
    """Rebuild frozen source scenes independently for every declared window."""
    from common import selected_cases, case, protocol, pair_path, sha, load_episode
    from sr_adapter import load_pair, restore_rng, check_scene, record_episode

    assert os.environ['SR_METHOD'] == 'search'
    config = protocol()
    declared = selected_cases(task_name, os.environ['SR_CASE_PHASE'])
    assert task_name in config['tasks']
    test_num = len(declared) if test_num is None else int(test_num)
    assert test_num == len(declared)
    assert int(st_seed) == int(config['task_seed_starts'][task_name])
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0
    policy_name = args['policy_name']
    eval_func = eval_function_decorator(policy_name, 'eval')
    reset_func = eval_function_decorator(policy_name, 'reset_model')
    args['eval_mode'] = True
    clear_cache_freq = args['clear_cache_freq']
    last_seed = st_seed

    # A success only ends its own rollout. Every scheduled window is still run.
    for now_id in [c['case_id'] for c in declared]:
        spec = case(task_name, now_id)
        scene = int(spec['source_canonical_scene_id'])
        assert spec['case_id'] == now_id
        assert spec['kind'] == 'window' and spec['arm'] == 'window165'
        assert sha(pair_path(task_name, now_id)) == spec['pair_sha256']
        previous = load_episode(task_name, 'search', now_id)
        if previous is not None:
            TASK_ENV.suc += int(previous['success'])
            TASK_ENV.test_num += 1
            last_seed = int(previous['scene_seed'])
            print('RESCUE_WINDOW_ALREADY_COMPLETE', task_name, now_id, flush=True)
            continue

        paired = load_pair(now_id)
        assert paired is not None, 'A frozen source canonical pair is required; no new expert admission'
        assert paired.get('task', task_name) == task_name and int(paired['episode_id']) == scene
        now_seed = int(paired['scene_seed'])
        assert now_seed == int(spec['scene_seed'])
        # Source pair keeps its original canonical ID and perturbation bytes.
        if 'perturbation' in paired:
            from scene_perturbation import install_scene_perturbation
            install_scene_perturbation(TASK_ENV, task_name, {'perturbation': paired['perturbation']})
        elif hasattr(TASK_ENV, '_sr_perturbation_state'):
            # The frozen wrapper exposes the original bound method via wraps.
            TASK_ENV.load_actors = TASK_ENV.load_actors.__wrapped__
            del TASK_ENV._sr_perturbation_state
            TASK_ENV._sr_initial_perturbation = None
        setup_rng = paired['setup_rng']
        restore_rng(setup_rng)
        try:
            # Canonical scene identity is independent of the output case/video id.
            TASK_ENV.setup_demo(now_ep_num=scene, seed=now_seed, is_test=True, **args)
        except Exception:
            TASK_ENV.close_env()
            raise
        instruction = paired['instruction']
        TASK_ENV.set_instruction(instruction=instruction)
        # Validates image/proprio/actor/physics hashes and restores rollout_rng.
        check_scene(TASK_ENV, instruction, now_seed, now_id, paired['episode_info'],
                    setup_rng, paired, model)
        last_seed = now_seed
        current_video_path = None
        episode_idx = now_id
        if TASK_ENV.eval_video_path is not None:
            current_video_path = Path(TASK_ENV.eval_video_path) / f'episode{episode_idx}.mp4'
            ffmpeg = subprocess.Popen([
                'ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo',
                '-pixel_format', 'rgb24', '-video_size', video_size, '-framerate', '10',
                '-i', '-', '-pix_fmt', 'yuv420p', '-vcodec', 'libx264', '-crf', '23',
                str(current_video_path)], stdin=subprocess.PIPE)
            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)

        succ = False
        reset_func(model)
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            need_obs = True
            if skip_get_obs_within_replan and hasattr(model, 'should_request_observation'):
                need_obs = bool(model.should_request_observation())
            observation = TASK_ENV.get_obs() if need_obs else None
            eval_func(TASK_ENV, model, observation)
            if TASK_ENV.eval_success:
                succ = True
                break
        if TASK_ENV.eval_video_path is not None:
            TASK_ENV._del_eval_video_ffmpeg()
            if current_video_path is None or not current_video_path.exists():
                raise FileNotFoundError(f'Expected eval video file not found: {current_video_path}')
            is_randomized = 'randomized' in str(args['task_config']).lower()
            renamed = Path(TASK_ENV.eval_video_path) / (
                f'episode{episode_idx}_randomized-{str(is_randomized).lower()}_success-{str(succ).lower()}.mp4')
            current_video_path.rename(renamed)

        record_episode(TASK_ENV, succ, now_seed, model)
        TASK_ENV.suc += int(succ)
        TASK_ENV.test_num += 1
        TASK_ENV.close_env(clear_cache=((TASK_ENV.test_num + 1) % clear_cache_freq == 0))
        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()
        print('RESCUE_WINDOW_EVAL_COMPLETE', task_name, now_id, 'scene', scene,
              spec['name'], 'seed', now_seed, 'success', bool(succ), flush=True)
    assert TASK_ENV.test_num == test_num
    return last_seed + 1, TASK_ENV.suc


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Parse overrides
    def parse_override_pairs(pairs):
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)

    return config


if __name__ == "__main__":
    from test_render import Sapien_TEST
    Sapien_TEST()

    usr_args = parse_args_and_config()

    main(usr_args)
