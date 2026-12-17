"""Replay saved fixed97 commands. Full300 is only a readout at original plan starts."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "phase_budget_closed_loop_20261125_v1"
TASK = "hanging_mug"
ROBOT = SOURCE / "robotwin_root"
SHARD = os.environ.get("MUG_REPLAY_SHARD", "all")
SCENES = {"all": list(range(1,12)), "late": [11,10,9]}[SHARD]
os.chdir(ROBOT)
sys.path.insert(0, str(ROBOT / "script"))
import eval_policy as driver
from common import load_episode, canonical_pair
from scene_perturbation import install_scene_perturbation
from sr_adapter import restore_rng, json_sha
import sr_adapter
from stage_observer import StageObserver
from runtime import ActionLoop, adapt_infer
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT


class Residuals:
    def reset(self):
        self.layers = [[] for _ in range(30)]
        self.count = 0

    def __call__(self, step, layer, before, after, residual, skip):
        assert not skip and (step, layer) == divmod(self.count, 30)
        self.count += 1
        self.layers[layer].append(residual.detach().reshape(-1))

    def finish(self):
        assert self.count == 300
        # Compute the same non-diagonal cosine as the original 12-task figure.
        x = torch.stack([torch.stack(layer) for layer in self.layers]).float()
        norm = torch.linalg.vector_norm(x, dim=2)
        cosine = (x @ x.transpose(1,2)) / (norm[:,:,None] * norm[:,None,:]).clamp_min(1e-16)
        small = norm < 1e-8
        cosine.masked_fill_(small[:,:,None] | small[:,None,:], 0)
        cosine.masked_fill_(small[:,:,None] & small[:,None,:], 1)
        cosine = cosine.clamp(-1,1).double()
        indices = torch.triu_indices(10, 10, offset=1)
        return float(cosine[:, indices[0], indices[1]].mean()), float(cosine.diagonal(offset=1,dim1=1,dim2=2).mean())


def replay(task, env, args, policy, seed, **kwargs):
    assert task == TASK
    args["eval_mode"] = True
    residuals = Residuals()
    instrumented = ActionLoop(policy.model, observer=residuals)
    reference = ActionLoop(policy.model)
    checked_native = False

    def run(*args):
        nonlocal checked_native
        pred = instrumented(*args)
        if not checked_native:
            torch.testing.assert_close(pred, reference(*args), rtol=0, atol=0)
            checked_native = True
        return pred

    infer = adapt_infer(policy.model, run)
    for scene in SCENES:
        dest = OUT / f"scene_{scene:02}.json"
        if dest.exists():
            continue
        index = 4*(scene-1)
        episode = load_episode(TASK, "search", index)
        pair = canonical_pair(TASK, index)
        assert episode["case"]["arm"] == "fixed97" and episode["canonical_scene_id"] == scene
        install_scene_perturbation(env, task, episode["case"])
        restore_rng(pair["setup_rng"])
        env.setup_demo(now_ep_num=scene, seed=pair["scene_seed"], is_test=True, **args)
        env.eval_video_path = None
        env.set_instruction(instruction=pair["instruction"])
        env.get_obs()  # Original check_scene's initial observation.
        restore_rng(pair["rollout_rng"])
        observer = StageObserver(TASK)
        observer.reset()
        prompt = DEFAULT_PROMPT.format(task=pair["instruction"])
        results = []
        for plan, row in enumerate(episode["plans"],1):
            observation = env.get_obs()
            state = observer.observe(env)
            state_hash = json_sha(state)
            img = policy._build_robotwin_image_tensor(observation)
            prop = policy._normalize_state(np.asarray(observation["joint_action"]["vector"], np.float32))
            h = hashlib.sha256(img.float().cpu().numpy().tobytes() + prop.float().cpu().numpy().tobytes() + prompt.encode()).hexdigest()
            assert h == row["input_sha256"], (scene,plan,"input mismatch",h,row["input_sha256"],"physics equal",state_hash==row["stage_observation_sha256"])
            assert state_hash == row["stage_observation_sha256"], (scene,plan,"physics mismatch")
            residuals.reset()
            infer(prompt=prompt,input_image=img,proprio=prop.to(device="cuda",dtype=torch.bfloat16),
                  initial_noise=torch.randn((1,32,14),generator=torch.Generator().manual_seed(42)),
                  seed=None, action_horizon=32,num_inference_steps=10,sigma_shift=5.,rand_device="cpu",
                  tiled=False,compile_action_infer=False)
            cosine, adjacent = residuals.finish()
            z0=episode["plans"][0]["stage_observation"]["object"]["pose"]["p"][2]
            roles=state["object_contact_roles"]
            lift="right_gripper" in roles and "table" not in roles and state["object"]["pose"]["p"][2]-z0>=.02
            results.append(dict(plan=plan,cosine=cosine,adjacent=adjacent,lift=lift,input_sha256=h,
                                stage_observation_sha256=state_hash))
            actions = policy._denormalize_action(torch.tensor(row["action"], dtype=torch.float32))[0]
            for j,action in enumerate(actions[:8]):
                if j and SHARD == "all":
                    env.get_obs()
                env.take_action(action,action_type="qpos")
                if env.eval_success or env.take_action_cnt>=env.step_lim:
                    break
            if plan%10==0:
                print("SCANNED",scene,plan,flush=True)
        assert env.take_action_cnt == episode["steps"] and bool(env.eval_success) == episode["success"]
        record=dict(scene=scene,success=episode["success"],steps=episode["steps"],plans=results)
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(record));tmp.replace(dest)
        print("COMPLETE_SCENE",scene,len(results),flush=True)
        env.close_env(clear_cache=True)
    completed = [json.loads((OUT / f"scene_{i:02}.json").read_text()) for i in SCENES]
    return seed, sum(item["success"] for item in completed)


if __name__ == "__main__":
    print("DEVICE",torch.cuda.is_available(),torch.cuda.get_device_name(0),flush=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(8)
    sr_adapter.install=lambda policy: None  # The control actions are already recorded.
    driver.eval_policy=replay
    cfg=json.loads((SOURCE/"runs"/TASK/"search/config.json").read_text())
    cfg["eval_output_dir"]=str(OUT/"runtime"/SHARD)
    cfg["eval_num_episodes"]=len(SCENES)
    driver.main(cfg)
