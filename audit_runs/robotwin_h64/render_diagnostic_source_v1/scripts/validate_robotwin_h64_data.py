"""Run the production H64 loader at real episode boundaries, without retries."""
import argparse
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import torch

from fastwam.datasets.lerobot import base_lerobot_dataset
from fastwam.utils import misc


def validate(dataset_root: Path, stats: Path, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(output.parent / "normalization_check")
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        cfg = compose(config_name="train", overrides=["task=robotwin_uncond_3cam_384_h64_1e-4"])
    # This diagnostic must fail on decoding errors instead of substituting a
    # random start. Training's existing retry behavior is not modified.
    base_lerobot_dataset.MAX_GETITEM_ATTEMPT = 1
    results = []
    for split in ("train", "val"):
        node = cfg.data[split]
        node.dataset_dirs = [str(dataset_root)]
        node.pretrained_norm_stats = str(stats)
        ds = instantiate(node, use_text_embed_cache=False)
        starts = ds.lerobot_dataset.episode_data_index["from"]
        ends = ds.lerobot_dataset.episode_data_index["to"]
        lengths = ends - starts
        if int(lengths.sum()) != len(ds):
            raise ValueError("Loader does not expose every episode frame as a conditioning start")
        order = torch.argsort(lengths)
        selected = sorted({int(order[0]), int(order[len(order) // 2]), int(order[-1])})
        records = []
        for episode in selected:
            start, end = int(starts[episode]), int(ends[episode])
            for index in sorted({start, max(start, end - 64), max(start, end - 17), end - 1}):
                sample = ds._get(index)
                expected_masks = {
                    "action_is_pad": torch.arange(64) + index >= end,
                    "proprio_is_pad": torch.arange(64) + index >= end,
                    "image_is_pad": torch.arange(0, 65, 4) + index >= end,
                }
                for name, expected in expected_masks.items():
                    torch.testing.assert_close(sample[name], expected, rtol=0, atol=0)
                assert sample["video"].shape == (3, 17, 384, 320)
                assert sample["action"].shape == sample["proprio"].shape == (64, 14)
                for name in ("video", "action", "proprio"):
                    assert torch.isfinite(sample[name]).all(), name
                for name, mask_name in (("action", "action_is_pad"), ("proprio", "proprio_is_pad")):
                    count = int((~sample[mask_name]).sum())
                    terminal = sample[name][count - 1]
                    torch.testing.assert_close(sample[name][count - 1:], terminal.expand_as(sample[name][count - 1:]))
                if index == end - 1:
                    torch.testing.assert_close(sample["video"], sample["video"][:, :1].expand_as(sample["video"]))
                record = {"episode_in_split": episode, "episode_length": end - start,
                          "index": index, "start_offset": index - start,
                          "valid_actions": int((~sample["action_is_pad"]).sum()),
                          "valid_video_frames": int((~sample["image_is_pad"]).sum())}
                records.append(record)
                print(json.dumps({"split": split, **record}), flush=True)
        results.append({"split": split, "episodes": len(starts), "conditioning_starts": len(ds),
                        "starts_without_full_h64": int(torch.minimum(lengths, torch.full_like(lengths, 63)).sum()),
                        "min_episode_length": int(lengths.min()), "max_episode_length": int(lengths.max()),
                        "decoded_boundary_samples": records})
        del ds
    with output.open("x") as stream:
        json.dump({"passed": True, "dataset": str(dataset_root), "stats": str(stats), "splits": results}, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    validate(args.dataset.resolve(), args.stats.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
