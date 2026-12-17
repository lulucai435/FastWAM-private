"""Fail-closed artifact verification for the reviewed 100-update adaptation stage."""
import argparse
import json
import math
from pathlib import Path

from omegaconf import OmegaConf
from verify_robotwin_h64_preflight import parse_training_records


def verify(root, checkpoint):
    root = Path(root)
    evidence = {}

    def nonempty(name):
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty artifact: {path}")
        evidence[name] = path.stat().st_size
        return path

    def read_json(name):
        return json.loads(nonempty(name).read_text())

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(read_json("data_validation.json")["passed"] is True, "Data validation failed")
    runtime = read_json("runtime.json")
    require(runtime["gpu_count"] == 1, "Wrong GPU count")
    nonempty("hardware.csv")
    cfg = OmegaConf.load(nonempty("train/config.yaml"))
    for key, value in dict(batch_size=8, gradient_accumulation_steps=8, max_steps=100,
                           save_every=50, learning_rate=1e-5, mixed_precision="bf16",
                           resume=None, eval_every=0).items():
        require(cfg[key] == value, f"Unexpected {key}")
    require(Path(cfg.init_checkpoint).resolve() == Path(checkpoint).resolve(), "Wrong initial weights")
    require(cfg.model.load_text_encoder is True, "Expected online T5")
    for split in ("train", "val"):
        require(cfg.data[split].num_frames == 65, "Expected H64")
        require(cfg.data[split].use_text_embed_cache is False, "Unexpected text cache")
    init = read_json("train/initialization.json")
    require(init["loaded_before_optimizer"] is True and init["optimizer_restored"] is False,
            "Expected weights-only initialization before optimizer")
    require(Path(init["checkpoint"]).resolve() == Path(checkpoint).resolve(), "Wrong initialization provenance")
    require(set(init["sections"]) == {"mot", "proprio_encoder"}, "Incomplete initialization")
    records = parse_training_records(nonempty("train_console.log").read_text())
    require([step for step, _, _ in records] == list(range(1, 101)), "Missing or duplicate training steps")
    require(all(total == 100 and math.isfinite(float(loss)) for _, total, loss in records),
            "Invalid training total or loss")
    for step in (50, 100):
        tag = f"step_{step:06d}"
        state_dir = f"train/checkpoints/state/{tag}"
        state = read_json(f"{state_dir}/trainer_state.json")
        require(state["global_step"] == step, "Wrong checkpoint step")
        require(state["epoch"] == 0 and state["batch_in_epoch"] == step * 8, "Wrong data progress")
        nonempty(f"train/checkpoints/weights/{tag}.pt")
        for name in ("scheduler.bin", "random_states_0.pkl",
                     "pytorch_model/mp_rank_00_model_states.pt",
                     "pytorch_model/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt"):
            nonempty(f"{state_dir}/{name}")
    return dict(completed=True, training_steps=list(range(1, 101)),
                losses=[float(loss) for _, _, loss in records], runtime=runtime,
                checkpoints=[50, 100], effective_batch=64, policy_quality_verified=False,
                checkpoint_check="Nonempty files and trainer metadata; no full tensor integrity scan",
                evidence=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.root, args.checkpoint)
    with (args.root / "FINETUNE_STAGE_COMPLETED.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("100-step fine-tune artifacts verified; policy quality not yet evaluated.")


if __name__ == "__main__":
    main()
