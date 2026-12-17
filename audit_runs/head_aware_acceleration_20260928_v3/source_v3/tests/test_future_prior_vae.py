"""Structural temporal-alignment tests with the real causal VAE, random tiny weights."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fastwam.models.wan22.wan_video_vae import VideoVAE38_


@torch.no_grad()
def test_real_causal_vae_uses_one_plus_four_groups_without_future_leakage(record_property):
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            vae = VideoVAE38_(dim=8, z_dim=4, dec_dim=8, num_res_blocks=1).eval()
            video = torch.randn(1, 3, 9, 32, 32)
        scale = [torch.zeros(4), torch.ones(4)]
        full = vae.encode(video, scale)
        prefix = vae.encode(video[:, :, :5], scale)
        observed = vae.encode(video[:, :, :1], scale)
        isolated_endpoint = vae.encode(video[:, :, 4:5], scale)
        assert full.shape == (1, 4, 3, 2, 2)
        assert prefix.shape == (1, 4, 2, 2, 2)
        assert observed.shape == isolated_endpoint.shape == (1, 4, 1, 2, 2)
        torch.testing.assert_close(full[:, :, :2], prefix, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(prefix[:, :, :1], observed, rtol=1e-5, atol=1e-6)
        # Input frames 5..8 correspond to action offsets +20..+32. They cannot
        # affect the native slot whose latest input is frame4/action+16.
        later_changed = video.clone()
        later_changed[:, :, 5:] += 10
        changed = vae.encode(later_changed, scale)
        torch.testing.assert_close(changed[:, :, :2], full[:, :, :2], rtol=1e-5, atol=1e-6)
        assert not torch.allclose(changed[:, :, 2:], full[:, :, 2:])
        assert not torch.allclose(prefix[:, :, 1:2], isolated_endpoint)
        # Encoding another clip must not leave stale temporal history behind.
        replay = vae.encode(video[:, :, :5], scale)
        torch.testing.assert_close(replay, prefix, rtol=0, atol=0)
        record_property("nine_frame_latent_shape", str(tuple(full.shape)))
        record_property("five_frame_latent_shape", str(tuple(prefix.shape)))
        record_property("prefix_vs_full_max_abs", float((prefix - full[:, :, :2]).abs().max()))
        record_property("future_slot_vs_isolated_endpoint_max_abs", float((prefix[:, :, 1:2] - isolated_endpoint).abs().max()))
        record_property("weights", "random tiny model; not released VAE performance evidence")
    finally:
        torch.set_num_threads(threads)
