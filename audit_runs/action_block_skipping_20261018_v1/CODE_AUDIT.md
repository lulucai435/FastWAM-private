# Code audit and frozen provenance

## Code audit

- The release configuration has **30 Action-DiT blocks**, hidden dimension 1024, FFN dimension 4096, 24 attention heads with head dimension 128. The worker verifies the loaded module count. H=32 and N=10 give 300 block invocations.
- `FastWAM.infer_action` encodes the input image, encodes the prompt, appends proprioception, prepares video tokens and masks, calls `MoT.prefill_video_cache_tensor` once, constructs the original sigma schedule, calls `_denoise_action_with_video_cache` ten times, applies the original scheduler update after each call, and returns CPU float32 actions.
- Each denoiser calls `ActionDiT.prepare`, the MoT action block loop, and `ActionDiT.post`. The actual block computation is assembled in `MoT._forward_action_with_video_cache_tensor_core`, rather than calling `DiTBlock.forward`. It includes modulation/norm, QKV and RoPE, mixed video/action SDPA, output projection and gate, text cross-attention, then FFN and gate.
- The block path has no persistent mutable state in eval mode. Parameters and video K/V are read-only. The experimental residual cache is local to one ten-step loop; step one executes and initializes every layer. Cache updates compute `output-input`; skipped layers compute `current_input+last_residual`. Bypass makes no tensor operation at a skipped layer.
- Existing `compile_action_infer=True` compiles video prefill and the single action denoiser with `reduce-overhead, fullgraph=True`. It marks graph steps and clones compiled prefill outputs to protect graph-owned buffers. An existing VAE video-encoding helper uses the cudagraphs backend; the action path's image encoding helper uses normal VAE encode.
- Whole-model fullgraph support is **not assumed**: prompt tokenization is host work, text output zero-padding uses a tensor-valued slice boundary, input noise begins on CPU, and action output returns to CPU. Those are outside the new capture scope. Action preparation allocates time embeddings, attention concatenations, and norm/RoPE intermediates. Shape-sensitive inputs include context length, camera latent tokens, horizon, and cache tensors. The actual worker records graph breaks/compile errors instead of inferring compatibility from code inspection.
- RoPE uses float64/complex intermediates before returning to the hidden dtype. This may constrain compiler optimizations; it is preserved exactly. BF16 refers to the model/input precision, not a claim that every internal operation is BF16.

## Frozen-source and input provenance

The source/config snapshot is copied from the successful `inference_breakdown_20261015_v1/source` experiment to reproduce its Full baseline. `source_manifest.json` hashes all 82 snapshot files. Its recorded current repository HEAD is `7faa71108368fbb3b6885649f112af607427a2d4`; the hashes, not HEAD alone, identify the actual experimental source.

`INPUTS.json` is the original input manifest. The same 12 states are selected by `episode_rank==1` and `rollout_phase=='early'`, preserving prompt, proprioception, image, and initial action noise. Input/checkpoint hashes are checked on the worker. Model and dataset paths are retained from the previous execution manifest.

