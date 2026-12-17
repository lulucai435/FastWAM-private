"""Replay untouched Experiment-A source in an isolated process, without probes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

REFERENCE_SOURCE_SHA256 = "4e6edc5811b753f580c0e730b36cb45366555c329d943a1c84f5f587255ee0fd"


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_source(root):
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
    if (manifest["content_sha256"] != REFERENCE_SOURCE_SHA256 or
            hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest() != REFERENCE_SOURCE_SHA256):
        raise ValueError("Not the pinned Experiment-A source")
    for entry in manifest["files"]:
        if digest(root / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Modified reference source: {entry['path']}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.source.resolve()
    verify_source(root)
    if any(name == "fastwam" or name.startswith("fastwam.") for name in sys.modules):
        raise RuntimeError("Reference must start in an isolated process before model imports")
    sys.path[:0] = [str(root / "src"), str(root / "experiments/libero"), str(root)]
    import hydra
    from hydra.utils import instantiate
    from eval_libero_single import (
        DEFAULT_PROMPT, _images_to_model_input, _load_model_checkpoint,
        load_dataset_stats_from_json, set_global_seed,
    )
    import eval_libero_single
    if not Path(eval_libero_single.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Reference evaluator imported from wrong source")
    args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible authorized GPU")
    with hydra.initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = hydra.compose(config_name="sim_libero", overrides=[
            f"ckpt={args.checkpoint}", f"EVALUATION.dataset_stats_path={args.stats}",
            "EVALUATION.sigma_shift=5.0", "EVALUATION.num_inference_steps=10", "AUDIT.enabled=false",
        ])
    metadata = json.loads(args.state.read_text())
    observation = args.state.parent / metadata["observation_file"]
    if digest(observation) != metadata["observation_sha256"]:
        raise ValueError("Reference observation mismatch")
    checkpoint_hash, stats_hash = digest(args.checkpoint), digest(args.stats)
    if checkpoint_hash != "1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579":
        raise ValueError("Reference checkpoint mismatch")
    if stats_hash != "30f81ad7d5076e97323e3328bce003e01a04cb21327b5bacd21bb72846768638":
        raise ValueError("Reference stats mismatch")
    set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    if not Path(sys.modules[type(model).__module__].__file__).resolve().is_relative_to(root):
        raise RuntimeError("Reference model imported from wrong source")
    _load_model_checkpoint(model, str(args.checkpoint))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(args.stats)))
    with np.load(observation, allow_pickle=False) as stored:
        images = {key.removeprefix("image_"): stored[key].copy() for key in stored.files if key.startswith("image_")}
        proprio = torch.from_numpy(stored["normalized_proprio"].copy())
    height, width = map(int, cfg.data.train.video_size)
    image = _images_to_model_input(images, cfg, processor, width, height, "cuda", model.torch_dtype)
    kwargs = dict(prompt=DEFAULT_PROMPT.format(task=metadata["task_description"]), input_image=image,
                  action_horizon=32, proprio=proprio, text_cfg_scale=1.0, num_inference_steps=10,
                  sigma_shift=5.0, rand_device="cpu", tiled=False,
                  initial_noise=torch.tensor(metadata["baseline"]["initial_noise"], dtype=torch.float32),
                  return_sampling_metadata=True)
    actions, nfe = {}, {}
    for compiled in (False, True):
        print(f"FROZEN_REFERENCE compiled={compiled}", flush=True)
        result = model.infer_action(**kwargs, compile_action_infer=compiled)
        actions[str(int(compiled))] = result["action"].detach().float().cpu().tolist()
        nfe[str(int(compiled))] = int(result["sampling"]["actual_nfe"])
    report = {"kind": "unmodified_experiment_A_same_mode_actions", "source_sha256": REFERENCE_SOURCE_SHA256,
              "state_sha256": digest(args.state), "checkpoint_sha256": checkpoint_hash,
              "stats_sha256": stats_hash, "model_module": str(sys.modules[type(model).__module__].__file__),
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "actual_nfe": nfe,
              "actions": actions}
    (args.output / "REFERENCE_ACTIONS.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
