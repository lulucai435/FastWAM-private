from __future__ import annotations

from pathlib import Path
from types import MethodType
import sys

import numpy as np
import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/libero"))

from analyze_feature_nstar_audit import (
    auc_ge6, benjamini_hochberg, cosine_distance, relative_l2,
    residual_rank_correlation, json_safe,
)
from extract_feature_nstar_audit import audited_states, load_labels
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.helpers.loader import _empty_video_dit_for_checkpoint


def test_existing_label_file_is_copied_without_recomputing(tmp_path):
    labels_path = tmp_path / "labels.csv"
    labels_path.write_text(
        "suite_name,task_id,episode_id,control_chunk_index,tolerance,required_nfe\n"
        "suite,2,3,4,0.005,8\n"
        "suite,2,3,4,0.01,5\n"
        "suite,2,3,4,0.02,2\n"
        "suite,2,3,4,0.05,1\n"
    )
    labels = load_labels(labels_path)
    assert labels == {"suite_task02_episode003_chunk0004": {0.005: 8, 0.01: 5, 0.02: 2}}
    episode = dict(suite_name="suite", task_id=2, episode_id=3, replans=[
        dict(control_chunk_index=4, oracle={"cold": "must not be inspected"})
    ])
    states = audited_states([episode], labels)
    assert states[0]["labels"][0.01] == 5


def test_label_state_mismatch_is_rejected(tmp_path):
    labels_path = tmp_path / "labels.csv"
    labels_path.write_text(
        "suite_name,task_id,episode_id,control_chunk_index,tolerance,required_nfe\n"
        "suite,0,0,0,0.005,8\n"
        "suite,0,0,0,0.01,4\n"
        "suite,0,0,0,0.02,2\n"
    )
    with pytest.raises(ValueError, match="differ"):
        audited_states([], load_labels(labels_path))


def test_distance_definitions_match_specification():
    previous = np.asarray([1.0, 0.0])
    current = np.asarray([0.0, 2.0])
    assert cosine_distance(current, previous) == pytest.approx(1.0)
    assert relative_l2(current, previous) == pytest.approx(np.sqrt(5.0))


def test_rank_partial_correlation_controls_task_and_baselines():
    rows = []
    for task in range(3):
        for index in range(6):
            baseline = float(index)
            rows.append(dict(suite_name="s", task_id=task, signal=baseline + 10 * task,
                             label=baseline + 20 * task, control=baseline))
    # The apparent association is fully explained by task/control ranks.
    assert np.isnan(residual_rank_correlation(rows, "signal", "label", ("control",)))


def test_auc_and_bh_are_deterministic():
    assert auc_ge6([0, 1, 2, 3], [2, 5, 6, 9]) == 1.0
    rows = [{"p_value": value} for value in (0.01, 0.04, 0.2)]
    benjamini_hochberg(rows)
    assert [row["fdr_q"] for row in rows] == pytest.approx([0.03, 0.06, 0.2])


def test_machine_summary_json_normalizes_numpy_and_nonfinite_values():
    assert json_safe({"count": np.int64(3), "missing": np.nan}) == {
        "count": 3, "missing": None,
    }


class _Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.num_heads = 2
        self.attn_head_dim = 4
        self.use_gradient_checkpointing = False


def test_feature_prefill_does_not_change_video_cache():
    mot = MoT({"video": _Expert(), "action": _Expert()})

    def build(self, expert, block, x, freqs, t_mod):
        del expert, block, freqs, t_mod
        zero = torch.zeros((1, 1, 8))
        return x, x + 1, x + 2, x, zero, zero, zero, zero, False

    def post(self, **kwargs):
        return kwargs["residual_x"] + 0.25

    mot._build_expert_attention_io = MethodType(build, mot)
    mot._apply_expert_post_block_tensor = MethodType(post, mot)
    kwargs = dict(
        video_tokens=torch.arange(32, dtype=torch.float32).reshape(1, 4, 8),
        video_freqs=torch.empty(0), video_t_mod=torch.empty(0),
        video_context=torch.empty(0), video_context_mask=torch.empty(0),
        video_attention_mask=torch.ones((4, 4), dtype=torch.bool),
    )
    plain_k, plain_v = mot.prefill_video_cache_tensor(**kwargs)
    feature_k, feature_v, features = mot.prefill_video_cache_tensor_with_pooled_features(**kwargs)
    assert len(features) == 2
    assert features[0].shape == (1, 3, 8)
    for left, right in zip(plain_k + plain_v, feature_k + feature_v):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch.testing.assert_close(features[0][0, 0], kwargs["video_tokens"][0].mean(dim=0) + 0.25)


def test_action_feature_forward_does_not_change_action_tokens():
    mot = MoT({"video": _Expert(), "action": _Expert()})

    def build(self, expert, block, x, freqs, t_mod):
        del expert, block, freqs, t_mod
        return x, x + 1, x + 2, x, *(torch.zeros((1, 1, 8)) for _ in range(4)), False

    def post(self, **kwargs):
        return kwargs["residual_x"] + 0.5

    mot._build_expert_attention_io = MethodType(build, mot)
    mot._apply_expert_post_block_tensor = MethodType(post, mot)
    kwargs = dict(
        action_tokens=torch.arange(32, dtype=torch.float32).reshape(1, 4, 8),
        action_freqs=torch.empty(0), action_t_mod=torch.empty(0),
        action_context=torch.empty(0), action_context_mask=torch.empty(0),
        video_cache_k=[torch.zeros((1, 2, 8)) for _ in range(2)],
        video_cache_v=[torch.zeros((1, 2, 8)) for _ in range(2)],
        action_attention_mask=torch.ones((4, 6), dtype=torch.bool),
    )
    plain = mot.forward_action_with_video_cache_tensor(**kwargs)
    featured, pooled = mot.forward_action_with_video_cache_tensor_with_pooled_features(**kwargs)
    torch.testing.assert_close(plain, featured, rtol=0, atol=0)
    assert len(pooled) == 2 and pooled[0].shape == (1, 8)
    torch.testing.assert_close(pooled[0][0], (kwargs["action_tokens"] + 0.5)[0].mean(dim=0))


def test_feature_extraction_is_opt_in_at_policy_api():
    import inspect
    parameter = inspect.signature(FastWAM.infer_action).parameters["video_feature_layers"]
    assert parameter.default is None
    action_parameter = inspect.signature(FastWAM.infer_action).parameters["action_feature_layers"]
    assert action_parameter.default is None


def test_empty_checkpoint_initializers_materialize_requested_dtype():
    original_dtype = torch.get_default_dtype()
    video = _empty_video_dit_for_checkpoint(
        dict(
            hidden_dim=8, in_dim=4, ffn_dim=16, out_dim=4, text_dim=12,
            freq_dim=8, eps=1e-6, patch_size=(1, 2, 2), num_heads=2,
            attn_head_dim=4, num_layers=1, has_image_input=False,
            seperated_timestep=True, require_vae_embedding=False,
            require_clip_embedding=False, fuse_vae_embedding_in_latents=True,
        ),
        device="cpu",
        torch_dtype=torch.bfloat16,
    )
    action = ActionDiT.from_pretrained(
        action_dit_config=dict(
            action_dim=7, hidden_dim=8, ffn_dim=16, num_heads=2,
            attn_head_dim=4, num_layers=1, text_dim=12, freq_dim=8, eps=1e-6,
        ),
        skip_dit_load_from_pretrain=True,
        device="cpu",
        torch_dtype=torch.bfloat16,
    )
    assert torch.get_default_dtype() == original_dtype
    for module in (video, action):
        assert {parameter.device.type for parameter in module.parameters()} == {"cpu"}
        assert {parameter.dtype for parameter in module.parameters()} == {torch.bfloat16}
    assert all(freq.device.type == "cpu" for freq in video.freqs)
    assert action.freqs.device.type == "cpu"
