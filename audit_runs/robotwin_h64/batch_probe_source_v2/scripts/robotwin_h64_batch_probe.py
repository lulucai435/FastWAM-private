"""Bounded single-GPU H64 capacity probe using the production trainer.

Only checkpoint writes and W&B are disabled. Real decoded samples and cached
frozen text contexts are replayed; throughput excludes decoding/text preparation.
Each batch candidate runs in a fresh process, with one warmup and two timed steps.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
ACCELERATE_CONFIGS = {
    "none": "scripts/accelerate_configs/accelerate_zero2_ds.yaml",
    "cpu": "scripts/accelerate_configs/accelerate_h64_smoke_cpu_offload.yaml",
}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def failure_details(exc):
    """Preserve the failing operation without serializing tensors or frame locals."""
    return dict(error_type=type(exc).__name__, error=str(exc),
                traceback="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def search_batches(trial, ceiling=32):
    """Exponential bracket then binary search; only confirmed CUDA OOM is a bound."""
    low, high, batch = 0, None, 1
    results = []
    while True:
        result = trial(batch)
        results.append(result)
        if result["status"] == "ok":
            low = batch
            if low == ceiling:
                break
        elif result["status"] == "cuda_oom":
            high = batch
        else:
            raise RuntimeError(f"Non-OOM failure at batch {batch}: {result['status']}")
        if high is not None:
            if high - low <= 1:
                break
            batch = (low + high) // 2
        else:
            batch = min(batch * 2, ceiling)
    return dict(completed=True, largest_tested_passing_batch=low,
                smallest_tested_oom_batch=high, ceiling=ceiling,
                ceiling_reached=low == ceiling, trials=results,
                interpretation="short-run capacity on fixed-shape real fixtures, not long-run stability or multi-GPU capacity")


def config(output, batch=1):
    from hydra import compose, initialize_config_dir
    from fastwam.utils.config_resolvers import register_default_resolvers
    register_default_resolvers()
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        return compose(config_name="train", overrides=[
            "task=robotwin_uncond_3cam_384_h64_1e-4", f"output_dir={output}",
            f"model.action_dit_pretrained_path={os.environ['FASTWAM_ACTION_BACKBONE']}",
            f"batch_size={batch}", "gradient_accumulation_steps=1", "num_workers=0",
            "max_steps=3", "log_every=1", "save_every=0", "eval_every=0",
            "wandb.enabled=false", "model.load_text_encoder=false", "resume=null"])


def prepare(output):
    import torch
    from hydra.utils import instantiate
    from types import SimpleNamespace
    from fastwam.utils import misc
    from fastwam.datasets.lerobot import base_lerobot_dataset
    from fastwam.models.wan22.helpers.loader import _resolve_configs, _load_registered_model
    from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
    from fastwam.models.wan22.fastwam import FastWAM
    cfg = config(output / "prepare")
    misc.register_work_dir(cfg.output_dir)
    cfg.data.train.dataset_dirs = [os.environ["FASTWAM_ROBOTWIN_DATA"]]
    cfg.data.train.pretrained_norm_stats = os.environ["FASTWAM_ROBOTWIN_STATS"]
    base_lerobot_dataset.MAX_GETITEM_ATTEMPT = 1
    ds = instantiate(cfg.data.train, use_text_embed_cache=False)
    starts = ds.lerobot_dataset.episode_data_index["from"]
    ends = ds.lerobot_dataset.episode_data_index["to"]
    samples, indices = [], []
    for episode in (0, len(starts) // 3, 2 * len(starts) // 3, len(starts) - 1):
        index = int(starts[episode])
        assert int(ends[episode]) - index >= 65
        sample = ds._get(index)
        assert tuple(sample["video"].shape) == (3, 17, 384, 320)
        assert tuple(sample["action"].shape) == (64, 14)
        assert not sample["action_is_pad"].any()
        samples.append(sample)
        indices.append(index)
    del ds
    _, text_cfg, _, tokenizer_cfg = _resolve_configs(
        model_id=cfg.model.model_id, tokenizer_model_id=cfg.model.tokenizer_model_id,
        redirect_common_files=True)
    text_cfg.download_if_necessary()
    tokenizer_cfg.download_if_necessary()
    encoder = _load_registered_model(text_cfg.path, "wan_video_text_encoder",
                                    torch_dtype=torch.bfloat16, device="cuda").eval()
    encoder.requires_grad_(False)
    holder = SimpleNamespace(text_encoder=encoder, device="cuda",
                             tokenizer=HuggingfaceTokenizer(name=tokenizer_cfg.path,
                                                            seq_len=128, clean="whitespace"))
    for sample in samples:
        context, mask = FastWAM.encode_prompt(holder, sample["prompt"])
        sample["context"] = context[0].cpu()
        sample["context_mask"] = mask[0].cpu()
    torch.save(samples, output / "real_samples.pt")
    dump(output / "sample_manifest.json", dict(indices=indices, samples=4,
         video_shape=[3, 17, 384, 320], action_shape=[64, 14], context_shape=[128, 4096],
         text_encoder_frozen=True, text_encoder_resident_during_training=False,
         dataset=os.environ["FASTWAM_ROBOTWIN_DATA"], throughput_excludes="video decoding and text encoding"))


def run_trial(output, batch, optimizer_offload="none"):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.trainer import Wan22Trainer
    from fastwam.utils import misc
    from fastwam.utils.logging_config import setup_logging
    from fastwam.utils.pytorch_utils import set_global_seed

    target = output / f"bs{batch}"
    target.mkdir(exist_ok=False)
    cfg = config(target, batch)
    misc.register_work_dir(target)
    setup_logging()
    OmegaConf.save(cfg, target / "config.yaml")
    records = []
    phase = {"name": "model_load"}

    class FixtureDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.samples = torch.load(output / "real_samples.pt", map_location="cpu", weights_only=False)

        def __len__(self):
            return max(4, batch * 3)

        def __getitem__(self, index):
            return {k: v.clone() if torch.is_tensor(v) else v
                    for k, v in self.samples[index % len(self.samples)].items()}

    class ProbeTrainer(Wan22Trainer):
        def save_checkpoint(self):
            # Capacity only: avoid writing ~100 GB checkpoints for every trial.
            return dict(weights_path="disabled_for_capacity_probe", state_path="disabled_for_capacity_probe")

        def _wandb_log(self, payload):
            torch.cuda.synchronize()
            now = time.perf_counter()
            loss = float(payload["train/loss"])
            if not math.isfinite(loss) or self.accelerator.optimizer_step_was_skipped:
                raise RuntimeError("Nonfinite loss or skipped optimizer step")
            records.append(dict(step=self.global_step, loss=loss, seconds=now - self.probe_clock,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            self.probe_clock = now
            torch.cuda.reset_peak_memory_stats()
            dump(target / "steps.json", records)

    try:
        set_global_seed(int(cfg.seed))
        model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda:0")
        assert model.text_encoder is None
        phase["name"] = "optimizer_and_deepspeed_initialization"
        trainer = ProbeTrainer(model, FixtureDataset(), cfg=cfg)
        ds_cfg = trainer.accelerator.state.deepspeed_plugin.deepspeed_config
        assert ds_cfg["zero_optimization"]["offload_optimizer"]["device"] == optimizer_offload
        assert trainer.accelerator.num_processes == 1
        dump(target / "resolved_deepspeed.json", ds_cfg)
        initialization_peak = torch.cuda.max_memory_allocated()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        trainer.probe_clock = time.perf_counter()
        phase["name"] = "forward_backward_optimizer_steps"
        trainer.train()
        if [r["step"] for r in records] != [1, 2, 3]:
            raise RuntimeError(f"Expected three optimizer steps, got {records}")
        seconds = sum(r["seconds"] for r in records[1:])
        result = dict(status="ok", batch=batch, records=records,
                      initialization_peak_allocated_bytes=initialization_peak,
                      measured_samples_per_second=2 * batch / seconds,
                      measured_step_seconds=seconds / 2)
    except torch.cuda.OutOfMemoryError as exc:
        result = dict(status="cuda_oom", batch=batch, phase=phase["name"],
                      **failure_details(exc), records=records,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as exc:
        dump(target / "result.json", dict(status="error", batch=batch, phase=phase["name"],
                                          **failure_details(exc)))
        raise
    dump(target / "result.json", result)
    print(json.dumps(result), flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def sweep(output, optimizer_offload="none"):
    def trial(batch):
        command = ["accelerate", "launch", "--config_file",
                   ACCELERATE_CONFIGS[optimizer_offload], "--num_processes", "1",
                   str(Path(__file__)), "trial", "--output", str(output), "--batch", str(batch),
                   "--optimizer-offload", optimizer_offload]
        with (output / f"bs{batch}_console.log").open("x") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        result = json.loads((output / f"bs{batch}/result.json").read_text())
        if completed.returncode != 0:
            raise RuntimeError(f"Trial process failed ({completed.returncode}); inspect bs{batch}_console.log")
        print(json.dumps(result), flush=True)
        return result
    report = search_batches(trial)
    report.update(gpu_count=1, optimizer_offload=optimizer_offload, precision="bf16", horizon=64,
                  gradient_accumulation_steps=1, timed_steps_per_trial=2, warmup_steps_per_trial=1,
                  fixture_replay=True, checkpoints_written=False, full_training_started=False)
    dump(output / "BATCH_CAPACITY.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "trial", "sweep"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--optimizer-offload", choices=tuple(ACCELERATE_CONFIGS), default="none")
    args = parser.parse_args()
    if not 1 <= args.batch <= 32:
        parser.error("Batch outside bounded range [1,32]")
    output = args.output.resolve()
    if args.mode == "prepare":
        prepare(output)
    elif args.mode == "trial":
        run_trial(output, args.batch, args.optimizer_offload)
    else:
        sweep(output, args.optimizer_offload)


if __name__ == "__main__":
    main()
