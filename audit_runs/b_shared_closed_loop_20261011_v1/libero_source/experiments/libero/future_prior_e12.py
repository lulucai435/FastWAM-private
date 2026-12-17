"""C0 causal RGB/feature residuals; no policy intervention or complete future GT.

Decoded frame zero is the observation; frames 1:4 are offsets +4,+8,+12.
Frame four (+16) is never returned by the primary decoding API. All feature
encodes are independent single-frame encodes through the frozen policy VAE.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

OFFSETS = (4, 8, 12)
SIGNALS = ("R4", "R8", "R12", "R4_12")
REPRESENTATIONS = ("rgb", "vae")


def realized_rgb(frames: dict) -> np.ndarray:
    """Fixed float RGB [0,1], bilinear antialiased resize per camera, no fitting.

    Input is exactly [0,4,8,12], not a five-frame clip. Output [4,3,224,448].
    Decoder RGB already has this layout, so both sides enter distance/feature
    extraction on the identical float RGB grid, without JPEG/uint8 prediction
    quantization. Normal policy observation preprocessing is not changed.
    """
    images = []
    if set(frames) != {"image", "wrist_image"}:
        raise ValueError("Expected exactly the two policy cameras")
    for camera in ("image", "wrist_image"):
        raw = np.asarray(frames[camera])
        if raw.shape != (4, 256, 256, 3) or raw.dtype != np.uint8:
            raise ValueError("E12 requires exactly four lossless frames at 0,4,8,12")
        value = torch.from_numpy(raw.copy()).permute(0, 3, 1, 2).float() / 255.0
        images.append(F.interpolate(value, size=(224, 224), mode="bilinear",
                                    align_corners=False, antialias=True).clamp(0, 1))
    return torch.cat(images, dim=-1).numpy()


@torch.no_grad()
def decode_prefix(vae, observation, prediction, *, device, dtype) -> np.ndarray:
    parts = [torch.as_tensor(value, device=device, dtype=dtype) for value in (observation, prediction)]
    if any(tuple(part.shape) != (1, 48, 1, 14, 28) for part in parts):
        raise ValueError("Expected native observation and future slot1 grids")
    decoded = vae.decode(torch.cat(parts, dim=2), device=device, tiled=False)
    if tuple(decoded.shape) != (1, 3, 5, 224, 448) or not torch.isfinite(decoded).all():
        raise ValueError("Native two-slot decoder must return five finite RGB frames")
    # Slice before exporting. No decoded +16 frame is saved or scored.
    return ((decoded[0, :, 1:4].float().clamp(-1, 1) + 1) / 2).permute(1, 0, 2, 3).cpu().numpy().copy()


@torch.no_grad()
def frozen_frame_features(vae, rgb, *, device, dtype) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, 224, 448):
        raise ValueError("Expected aligned float RGB frames")
    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("RGB outside fixed [0,1] range")
    result = []
    # Separate calls reset temporal history for EVERY predicted/realized frame.
    # A batch/clip encode would change the representation's causal meaning.
    for frame in rgb:
        x = (torch.as_tensor(frame.copy(), device=device, dtype=dtype) * 2 - 1)[None, :, None]
        feature = vae.model.encode(x, vae.scale)
        if tuple(feature.shape) != (1, 48, 1, 14, 28) or not torch.isfinite(feature).all():
            raise ValueError("Invalid frozen single-frame policy-VAE feature")
        result.append(feature[0, :, 0].float().cpu().numpy().copy())
    return np.stack(result)


def temporal_distances(predicted, realized) -> np.ndarray:
    """RMSE per timestamp plus mean of three scalar distances (not pooled RMS)."""
    predicted, realized = np.asarray(predicted, dtype=np.float64), np.asarray(realized, dtype=np.float64)
    if predicted.shape != realized.shape or predicted.ndim < 2 or predicted.shape[0] != 3:
        raise ValueError("Only aligned +4,+8,+12 arrays may be scored")
    if not np.isfinite(predicted).all() or not np.isfinite(realized).all():
        raise ValueError("Nonfinite residual input")
    values = np.sqrt(np.mean((predicted - realized).reshape(3, -1) ** 2, axis=1))
    return np.r_[values, values.mean()]


@torch.no_grad()
def verify_decoder_indexing(vae, observation, prediction, *, device, dtype) -> dict:
    """Instrument the actual decoder, not a report or inferred output shape alone.

    Called on released weights before analysis. The learned slot1 is predicted
    from state t; its four decoded frames may depend on the whole predicted
    slot, but never on a realized +16 observation.
    """
    z0, z1 = [torch.as_tensor(v, device=device, dtype=dtype) for v in (observation, prediction)]
    chunks = []

    def hook(module, args, kwargs, output):
        chunks.append({"first_chunk": bool(kwargs.get("first_chunk", False)),
                       "input_latent_frames": int(args[0].shape[2]),
                       "output_frames": int(output[0].shape[2])})

    handle = vae.model.decoder.register_forward_hook(hook, with_kwargs=True)
    try:
        full = vae.decode(torch.cat((z0, z1), dim=2), device=device, tiled=False).float()
    finally:
        handle.remove()
    expected = [{"first_chunk": True, "input_latent_frames": 1, "output_frames": 1},
                {"first_chunk": False, "input_latent_frames": 1, "output_frames": 4}]
    if chunks != expected or tuple(full.shape) != (1, 3, 5, 224, 448):
        raise ValueError(f"Decoder temporal indexing failed: {chunks}, {tuple(full.shape)}")
    isolated = vae.decode(z0, device=device, tiled=False).float()
    altered = vae.decode(torch.cat((z0, z1 + 1), dim=2), device=device, tiled=False).float()
    replay = vae.decode(torch.cat((z0, z1), dim=2), device=device, tiled=False).float()
    if not all(torch.isfinite(x).all() for x in (full, isolated, altered, replay)):
        raise ValueError("Nonfinite decoder verification")
    # Causal ordering and reset must hold, not merely frame counts.
    if not torch.equal(full[:, :, :1], isolated) or not torch.equal(full[:, :, :1], altered[:, :, :1]):
        raise ValueError("Future latent altered the decoded observation frame")
    if not torch.equal(full, replay) or torch.equal(full[:, :, 1:], altered[:, :, 1:]):
        raise ValueError("Decoder cache reset or future-slot sensitivity failed")
    return {"passed": True, "decoder_class": type(vae.model).__name__, "chunks": chunks,
            "decoded_offsets": [0, 4, 8, 12, 16], "primary_indices": [1, 2, 3],
            "primary_offsets": list(OFFSETS), "realized_future_frames_used": 0,
            "observation_frame_bitwise_prefix_invariant": True,
            "future_slot_changes_future_not_observation": True,
            "cache_reset_bitwise_replay": True,
            "future_slot_max_abs_change": float((full[:, :, 1:] - altered[:, :, 1:]).abs().max()),
            "meaning": "slot0 emits 1 frame; slot1 emits next 4 frames in order; training cadence is 4 actions/frame"}
