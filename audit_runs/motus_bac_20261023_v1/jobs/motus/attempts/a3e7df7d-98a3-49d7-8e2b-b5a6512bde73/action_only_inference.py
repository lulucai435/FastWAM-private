def inference_step(self, first_frame: torch.Tensor, state: torch.Tensor=None, num_inference_steps: int=50, language_embeddings: Optional[List[torch.Tensor]]=None, vlm_inputs: Optional[List]=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Joint inference for video and action prediction.

    Args:
        first_frame: Initial frame [B, C, H, W]
        texts: Text instructions for VLM
        images: Optional images for VLM
        state: Initial robot state [B, state_dim]
        num_inference_steps: Number of denoising steps
        language_embeddings: Pre-encoded T5 embeddings for WAN model

    Returns:
        Tuple of (predicted_frames, predicted_actions)
    """
    B = first_frame.shape[0]
    language_embeddings = [emb.to(self.device).to(self.dtype) for emb in language_embeddings]
    state = state.to(self.device).to(self.dtype)
    first_frame = first_frame.to(self.device).to(self.dtype)
    first_frame_norm = (first_frame * 2.0 - 1.0).unsqueeze(2)
    with torch.no_grad():
        condition_frame_latent = self.video_model.encode_video(first_frame_norm.to(self.dtype))
    (B, C_latent, f_latent, H_latent, W_latent) = condition_frame_latent.shape
    num_total_latent_frames = 1 + self.config.num_video_frames // 4
    video_latent = torch.randn((B, C_latent, num_total_latent_frames, H_latent, W_latent), device=self.device, dtype=self.dtype)
    video_latent[:, :, 0:1] = condition_frame_latent
    action_shape = (B, self.config.action_chunk_size, self.config.action_dim)
    action_latent = torch.randn(action_shape, device=self.device, dtype=self.dtype)
    und_tokens = self.und_module.extract_und_features(vlm_inputs)
    processed_t5_context = self.video_module.preprocess_t5_embeddings(language_embeddings)
    timesteps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=self.device, dtype=self.dtype)
    for i in range(num_inference_steps):
        t = timesteps[i]
        t_next = timesteps[i + 1]
        dt = t_next - t
        video_t_scaled = (t * 1000).expand(B).to(self.dtype)
        action_t_scaled = (t * 1000).expand(B).to(self.dtype)
        video_tokens = self.video_module.prepare_input(video_latent.to(self.dtype))
        state_tokens = state.unsqueeze(1).to(self.dtype)
        registers = self.action_expert.registers.expand(B, -1, -1)
        action_tokens = self.action_expert.input_encoder(state_tokens, action_latent, registers)
        und_tokens = self.und_module.extract_und_features(vlm_inputs)
        with torch.autocast(device_type='cuda', dtype=self.video_model.precision):
            (video_head_time_emb, video_adaln_params) = self.video_module.get_time_embedding(video_t_scaled, video_tokens.shape[1])
            (action_head_time_emb, action_adaln_params) = self.action_module.get_time_embedding(action_t_scaled, action_tokens.shape[1])
            for layer_idx in range(self.config.num_layers):
                video_adaln_modulation = self.video_module.compute_adaln_modulation(video_adaln_params, layer_idx)
                action_adaln_modulation = self.action_module.compute_adaln_modulation(action_adaln_params, layer_idx)
                (video_tokens, action_tokens, und_tokens) = self.video_module.process_joint_attention(video_tokens, action_tokens, video_adaln_modulation, action_adaln_modulation, layer_idx, self.action_expert.blocks[layer_idx], und_tokens, self.und_expert.blocks[layer_idx])
                video_tokens = self.video_module.process_cross_attention(video_tokens, video_adaln_params, layer_idx, processed_t5_context)
                video_tokens = self.video_module.process_ffn(video_tokens, video_adaln_modulation, layer_idx)
                action_tokens = self.action_module.process_ffn(action_tokens, action_adaln_modulation, layer_idx)
                und_tokens = self.und_module.process_ffn(und_tokens, layer_idx)
            video_velocity = self.video_module.apply_output_head(video_tokens, video_head_time_emb)
            action_pred_full = self.action_expert.decoder(action_tokens, action_head_time_emb)
            action_velocity = action_pred_full[:, 1:-self.action_expert.config.num_registers, :]
            video_latent = video_latent + video_velocity * dt
            action_latent = action_latent + action_velocity * dt
            video_latent[:, :, 0:1] = condition_frame_latent
    self._last_video_latent = video_latent
    predicted_frames = None
    predicted_actions = action_latent.float()
    return (predicted_frames, predicted_actions)
