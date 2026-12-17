from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_robotwin_task_setup import ProbeFinished, run_probe, setup_probe, validate_observation


def observation():
    return {"observation": {k: {"rgb": np.zeros((4, 6, 3), dtype=np.uint8)}
                            for k in ("head_camera", "left_camera", "right_camera")},
            "joint_action": {"vector": np.zeros(14)}}


def test_observation_contract():
    assert validate_observation(observation())["joint_state_shape"] == [14]


@pytest.mark.parametrize("issue", ["camera", "state", "nan"])
def test_observation_rejects_bad_contract(issue):
    obs = observation()
    if issue == "camera":
        obs["observation"]["head_camera"]["rgb"] = np.zeros((4, 6))
    elif issue == "state":
        obs["joint_action"]["vector"] = np.zeros(13)
    else:
        obs["joint_action"]["vector"][0] = np.nan
    with pytest.raises(ValueError):
        validate_observation(obs)


def test_setup_uses_evaluation_seed_and_closes_without_playing():
    class Task:
        def setup_demo(self, **kwargs):
            self.kwargs = kwargs
        def get_obs(self):
            return observation()
        def close_env(self):
            self.closed = True
    task = Task()
    config = {"task_config": "demo_randomized", "render_freq": 5}
    with pytest.raises(ProbeFinished) as exc:
        setup_probe("click_alarmclock", task, config, None, 4300000)
    assert task.kwargs["seed"] == 4300000 and task.kwargs["is_test"]
    assert task.kwargs["eval_mode"] and task.kwargs["render_freq"] == 0
    assert config["render_freq"] == 5 and task.closed
    assert not exc.value.result["expert_admission_verified"]


def test_factory_never_loads_policy_and_result_writer_is_unreachable():
    namespace = {"eval_function_decorator": object(), "eval_policy": object()}
    exec("def main(args):\n model = eval_function_decorator('fastwam_policy', 'get_model')(args)\n eval_policy(model)\n raise AssertionError('fake result write reached')", namespace)
    original = dict(namespace)
    def probe(model):
        assert model is None
        raise ProbeFinished({"passed": True})
    assert run_probe(namespace["main"], {}, probe) == {"passed": True}
    assert namespace["eval_policy"] is original["eval_policy"]
    assert namespace["eval_function_decorator"] is original["eval_function_decorator"]
