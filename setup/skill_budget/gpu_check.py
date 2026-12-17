import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expose a single GPU with CUDA_VISIBLE_DEVICES")
print("GPU", torch.cuda.get_device_name(0), "PyTorch", torch.__version__, "cuDNN", torch.backends.cudnn.version())
if not torch.cuda.is_bf16_supported() or torch.backends.cudnn.version() != 90701:
    raise SystemExit("Check BF16 support and the pinned cuDNN 9.7.1 environment")
import run  # loads the archived evaluator and changes cwd to the local robot root
from common import START
from test_render import Sapien_TEST
from envs.robot.planner import CuroboPlanner
from fastwam_policy.deploy_policy import get_model
from budget_router import Router
from video_policy import PrefillGraph
from model_io import counters

Sapien_TEST()
for task in START:
    run.class_decorator(task)
print("Renderer, cuRobo, model imports and ten task constructors passed")
