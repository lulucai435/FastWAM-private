"""One model per small block of scenes, with a fresh simulator per arm."""
import os
import sys
import traceback
import numpy as np
from common import ROOT,SOURCE,ARMS,START,read,write,protocol,pair_path,receipt,sha,validate,source_manifest
from sr_adapter import capture_rng,restore_rng,seed_scene,check_scene,record_episode
from scene_admission import next_candidate,record_event,expected_expert_rejection
from native_recovery import empty_failed_dustbin_grasp

os.chdir(SOURCE/"robotwin_root")
sys.path.append(str(SOURCE/"robotwin_root/script"))
import eval_policy as driver
from eval_policy import class_decorator,UnStableError,generate_episode_descriptions

def admit(task_name,scene,args,st_seed,instruction_type):
    path=pair_path(task_name,scene)
    if path.exists():
        pair=read(path)
        assert pair["manifest_sha256"]==source_manifest()
        return pair
    while True:
        now_seed = next_candidate(ROOT, task_name, scene, st_seed,
                                  protocol()['max_seed_candidates'])
        record_event(ROOT, task_name, scene, now_seed, 'candidate_started')
        seed_scene(now_seed)
        render_freq = args['render_freq']
        args['render_freq'] = 0
        try:
            TASK_ENV = class_decorator(task_name)
            TASK_ENV.setup_demo(now_ep_num=scene, seed=now_seed, is_test=True, **args)
            episode_info = TASK_ENV.play_once()
            expert_ok = bool(TASK_ENV.plan_success and TASK_ENV.check_success())
            TASK_ENV.close_env()
        except UnStableError as error:
            TASK_ENV.close_env()
            args['render_freq'] = render_freq
            record_event(ROOT, task_name, scene, now_seed, 'expert_rejected', repr(error))
            continue
        except Exception as error:
            reject = expected_expert_rejection(error) or empty_failed_dustbin_grasp(task_name, TASK_ENV, error)
            TASK_ENV.close_env()
            args['render_freq'] = render_freq
            if reject:
                record_event(ROOT, task_name, scene, now_seed, 'expert_rejected', repr(error))
                print('EXPERT_SCENE_REJECTED', now_seed, repr(error), flush=True)
                continue
            record_event(ROOT, task_name, scene, now_seed, 'fatal_error', traceback.format_exc())
            raise
        args['render_freq'] = render_freq
        if not expert_ok:
            record_event(ROOT, task_name, scene, now_seed, 'expert_rejected',
                         'native expert plan_success/check_success false')
            continue
        record_event(ROOT, task_name, scene, now_seed, 'expert_accepted')
        # Preserve the prior experiment's reconstruction semantics: RNG
        # immediately after expert completion, then a fresh setup_demo.
        setup_rng = capture_rng()
        restore_rng(setup_rng)
        try:
            TASK_ENV = class_decorator(task_name)
            TASK_ENV.setup_demo(now_ep_num=scene, seed=now_seed, is_test=True, **args)
        except UnStableError as error:
            TASK_ENV.close_env()
            record_event(ROOT, task_name, scene, now_seed, 'reconstruction_rejected', repr(error))
            continue
        except Exception:
            TASK_ENV.close_env()
            record_event(ROOT, task_name, scene, now_seed, 'fatal_error', traceback.format_exc())
            raise
        results = generate_episode_descriptions(args['task_name'], [episode_info['info']], 100)
        instruction = str(np.random.choice(results[0][instruction_type]))
        break
    from cohort import restore_native_state
    import hashlib
    from sr_adapter import ordered
    env,task,info = TASK_ENV,task_name,episode_info["info"]
    env.set_instruction(instruction)
    restored = restore_native_state(task,env,info)
    obs = env.get_obs()
    arrays = {k:obs['observation'][k]['rgb'] for k in ('head_camera','left_camera','right_camera')}
    arrays['proprio'] = obs['joint_action']['vector']
    hashes = {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items()}
    actors, articulations = [], []
    for actor in env.scene.get_all_actors():
        pose = actor.get_pose()
        actors.append(dict(name=actor.get_name(),p=pose.p.tolist(),q=pose.q.tolist()))
    for actor in env.scene.get_all_articulations():
        pose = actor.get_root_pose()
        articulations.append(dict(name=actor.get_name(),p=pose.p.tolist(),q=pose.q.tolist(),
                                  qpos=actor.get_qpos().tolist(),qvel=actor.get_qvel().tolist()))
    pair=dict(task=task,episode_id=scene,scene_seed=now_seed,setup_rng=setup_rng,rollout_rng=capture_rng(),
              manifest_sha256=source_manifest(),episode_info=info,instruction=instruction,hashes=hashes,
              initial_state=dict(actors=ordered(actors),articulations=ordered(articulations),native_success_setup=restored))
    env.close_env(clear_cache=True)
    write(path,pair)
    record_event(ROOT,task,scene,now_seed,"canonical_saved",sha(path))
    return pair

def evaluate(task_name, unused, args, model, st_seed, test_num, video_size, instruction_type, skip_get_obs_within_replan):
    assert not skip_get_obs_within_replan and instruction_type=="unseen"
    args["eval_mode"]=True
    args.pop("eval_video_save_dir",None)
    successes=0
    for scene in scenes:
        pair=admit(task_name,scene,args,st_seed,instruction_type)
        seed=pair["scene_seed"]
        assert START[task_name]+scene*1000 <= seed < START[task_name]+scene*1000+500
        for arm in ARMS:
            os.environ["SR_ARM"]=arm
            path=receipt(arm,task_name,scene)
            if not path.exists():
                restore_rng(pair["setup_rng"])
                env=class_decorator(task_name)
                env.setup_demo(now_ep_num=scene,seed=seed,is_test=True,**args)
                env.set_instruction(pair["instruction"])
                check_scene(env,pair["instruction"],seed,scene,pair["episode_info"],pair,model)
                model.reset()
                while env.take_action_cnt < env.step_lim and not env.eval_success:
                    model.step(env,env.get_obs())
                record_episode(env,env.eval_success,seed,model)
                env.close_env(clear_cache=True)
            episode=read(path)
            validate(episode)
            successes+=episode["success"]
    return seed+1,successes

if __name__=="__main__":
    from test_render import Sapien_TEST
    Sapien_TEST()
    task=os.environ["SR_TASK"]
    start=int(sys.argv[1])
    scenes=range(start,min(100,start+5)) if start<100 else [100]
    config=read(ROOT/f"{task}.json")
    config.update(eval_num_episodes=len(scenes)*len(ARMS),eval_output_dir=os.environ["SR_OUTPUT"])
    driver.eval_policy=evaluate
    driver.main(config)
