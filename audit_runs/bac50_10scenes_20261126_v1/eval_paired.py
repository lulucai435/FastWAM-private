"""Run the released RoboTwin evaluator on a previously admitted, immutable scene."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from common import SOURCE, ARMS, cases, existing_pair, load_episode, protocol
from sr_adapter import check_scene, restore_rng, record_episode

# Use the identical scene setup, embodiment, model loading, renderer and policy entry points.
script = SOURCE/'robotwin_root/script/eval_policy.py'
spec = importlib.util.spec_from_file_location('reference_eval', script)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


def evaluate(task_name, TASK_ENV, args, model, st_seed, test_num=None, video_size=None,
             instruction_type=None, skip_get_obs_within_replan=False):
    indices = json.loads(os.environ['SR_CASE_IDS'])
    arm = os.environ['SR_ARM']
    assert indices and len(indices) == len(set(indices)) == test_num
    assert st_seed == protocol()['task_seed_starts'][task_name] and arm in ARMS
    eval_func = native.eval_function_decorator(args['policy_name'], 'eval')
    reset_func = native.eval_function_decorator(args['policy_name'], 'reset_model')
    args['eval_mode'] = True
    clear_cache_freq = args['clear_cache_freq']
    successes = completed = 0
    for now_id in indices:
        spec = cases(task_name)[now_id]
        assert spec['arm'] == arm and spec['task'] == task_name
        scene = spec['scene_id']
        paired = existing_pair(task_name, scene)
        if paired is None:
            raise FileNotFoundError(f'Unpublished canonical scene {task_name}/{scene}')
        now_seed = int(paired['scene_seed'])
        previous = load_episode(task_name, now_id)
        if previous is not None:
            successes += int(previous['success'])
            completed += 1
            last_seed = now_seed
            continue
        restore_rng(paired['setup_rng'])
        TASK_ENV = native.class_decorator(task_name)
        try:
            TASK_ENV.setup_demo(now_ep_num=scene, seed=now_seed, is_test=True, **args)
        except Exception:
            TASK_ENV.close_env()
            raise
        instruction = paired['instruction']
        TASK_ENV.set_instruction(instruction=instruction)
        check_scene(TASK_ENV, instruction, now_seed, now_id, paired['episode_info'], paired, model)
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
        successes += int(succ)
        completed += 1
        TASK_ENV.close_env(clear_cache=((now_id + 2) % clear_cache_freq == 0))
        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()
        print('NATIVE_CASE_COMPLETE', task_name, now_id, 'scene', scene,
              spec['arm'], 'seed', now_seed, 'success', bool(succ), flush=True)

    assert completed == test_num
    return last_seed + 1, successes


if __name__ == '__main__':
    sys.path.append(str(script.parent))
    from test_render import Sapien_TEST
    Sapien_TEST()
    native.eval_policy = evaluate
    native.main(native.parse_args_and_config())
