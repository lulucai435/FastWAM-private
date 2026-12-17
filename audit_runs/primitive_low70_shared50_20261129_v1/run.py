"""Replay both online interventions against the admitted native no-prefix shared97 cases."""
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT as REFERENCE, canonical_pair, case, episode_path, load_episode, pair_path, read, sha, write
from primitive import ARMS, ROOT, TASKS, OnlineController, masks
from reference_adapter import check_scene, restore_rng
import sr_adapter

assert Path(sr_adapter.__file__).resolve() == ROOT / "sr_adapter.py"

TASK = os.environ["SR_TASK"]
assert TASK in TASKS
OUT = Path(os.environ["SR_OUTPUT"])
os.chdir(REFERENCE / "robotwin_root")
sys.path.insert(0, str(REFERENCE / "robotwin_root/script"))
import eval_policy as driver


def evaluate(task, unused_env, args, model, seed, test_num, video_size=None, **options):
    assert task == TASK and test_num == 20 and video_size and not options["skip_get_obs_within_replan"]
    args["eval_mode"] = True
    records = []
    controls = {r["scene"]: r for r in read(ROOT/"controls.json") if r["task"] == task}
    for scene in range(10):
        control_index = 2 * scene
        assert case(task, control_index)["arm"] == "shared50"
        base_path = episode_path(task, "search", control_index)
        baseline = load_episode(task, "search", control_index)
        pair = canonical_pair(task, control_index)
        assert sha(base_path) == controls[scene]["base_sha256"]
        assert sha(pair_path(task, control_index)) == controls[scene]["pair_sha256"]
        assert baseline["plans"][0]["mask_sha256"] == masks()[97]["mask_sha256"]
        for arm_index in (scene % 2, 1 - scene % 2):
            arm = ARMS[arm_index]
            run_id = control_index + arm_index
            path = OUT / f"{scene:02d}_{arm}.json"
            if path.exists():
                result = read(path)
                assert result["study_sha256"] == sha(ROOT / "manifest.sha256")
                assert result["base_sha256"] == sha(base_path) and result["trace_sha256"] == sha(result["trace"])
                assert result["video_sha256"] == sha(result["video"])
            else:
                restore_rng(pair["setup_rng"])
                env = driver.class_decorator(task)
                env.setup_demo(now_ep_num=scene, seed=pair["scene_seed"], is_test=True, **args)
                env.set_instruction(instruction=pair["instruction"])
                check_scene(env, pair["instruction"], pair["scene_seed"], control_index,
                            pair["episode_info"], pair["setup_rng"], pair, None)
                restore_rng(pair["rollout_rng"])
                model.reset()
                model._sr_episode = run_id
                model._sr_control97 = baseline
                model._sr_diverged = False
                model._sr_plans = []
                model._sr_router.reset({"arm": arm})
                controller = OnlineController(task, arm, env)
                model._sr_controller = controller
                trace = OUT / "episodes" / f"{run_id:04d}.plans.jsonl"
                trace.write_text("")
                video = path.with_suffix(".mp4")
                encoder = subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo",
                    "-pixel_format","rgb24","-video_size",video_size,"-framerate","10","-i","-",
                    "-pix_fmt","yuv420p","-vcodec","libx264","-crf","23",str(video)],stdin=subprocess.PIPE)
                env._set_eval_video_ffmpeg(encoder)
                print("START", task, scene, arm, flush=True)
                start = time.perf_counter()
                try:
                    while env.take_action_cnt < env.step_lim and not env.eval_success:
                        model.step(env, env.get_obs())
                finally:
                    env._del_eval_video_ffmpeg()
                elapsed = time.perf_counter()-start
                assert encoder.returncode == 0 and video.stat().st_size > 0
                plans = model._sr_plans
                assert len(plans) == model.planning_calls and plans and plans[0]["budget"] == 70
                high = []
                for i, p in enumerate(plans):
                    assert p["planning_index"] == i and p["budget"] == p["layer_calls"]
                    assert p["mask_sha256"] == masks()[p["budget"]]["mask_sha256"]
                    if p["budget"] == 97:
                        assert p["decision"]["primitive"]["status"] == "inside"
                        high.append(i+1)
                assert len(high) == controller.primitive.upgrades <= 3
                if not model._sr_diverged:
                    assert (bool(env.eval_success),env.take_action_cnt,len(plans)) == (
                        baseline["success"],baseline["steps"],baseline["replans"])
                final = controller.primitive.observe(controller.observer.observe(env)) if controller.observer else None
                result = dict(task=task,scene=scene,seed=pair["scene_seed"],arm=arm,
                    success=bool(env.eval_success),baseline_success=baseline["success"],
                    plans97=high,steps=env.take_action_cnt,baseline_steps=baseline["steps"],
                    replans=len(plans),total_layer_calls=sum(p["layer_calls"] for p in plans),
                    entered=any(p["decision"]["primitive"]["entered"] for p in plans) if final else None,
                    final_primitive=final["status"] if final else None,wall_s=elapsed,
                    warmup_ms=sum(p["warmup_ms"] for p in plans),baseline_replans=baseline["replans"],
                    baseline_selection_and_model_ms=baseline["total_selection_and_model_ms"],
                    selection_and_model_ms=sum(p["selection_and_model_ms"] for p in plans),
                    study_sha256=sha(ROOT/"manifest.sha256"),base_path=str(base_path),base_sha256=sha(base_path),
                    pair_sha256=sha(pair_path(task,control_index)),trace=str(trace),trace_sha256=sha(trace),
                    video=str(video),video_sha256=sha(video))
                env.close_env(clear_cache=True)
                write(path,result)
            records.append(result)
            print("DONE",task,scene,arm,result["success"],result["plans97"],flush=True)
            write(OUT/"results.json",dict(completed=len(records),target=20,records=records))
    return seed, sum(r["success"] for r in records)

if __name__ == "__main__":
    (OUT/"episodes").mkdir(parents=True,exist_ok=True)
    cfg = read(REFERENCE/"runs"/TASK/"search/config.json")
    cfg.update(eval_output_dir=str(OUT),eval_num_episodes=20)
    driver.eval_policy = evaluate
    driver.main(cfg)
