"""Capture same-query attention and projected head similarities on frozen RoboTwin states."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from run_profile import make_model, input_for_state


ROOT = Path('/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1')
LAYERS = (0, 5, 10, 14, 15, 17, 20, 23, 25, 27, 28, 29)
STEPS = 10
HEADS = 24
QUERIES = 32


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def profile_archive(state_id: int) -> Path:
    shard = state_id // 27
    path = ROOT / f'gpu_profile_full_s{shard:02d}/raw_attention/state_{state_id:03d}.npz'
    assert path.is_file(), path
    return path


def cosine_matrix(vectors: torch.Tensor) -> torch.Tensor:
    """vectors [batch, query, head, feature] -> cosine [query, head, head]."""
    assert vectors.ndim == 4 and vectors.shape[0] == 1
    unit = F.normalize(vectors.float(), dim=-1, eps=1e-12)
    return torch.matmul(unit, unit.transpose(-1, -2))[0]


@contextmanager
def observe_projected_heads(model):
    """Read SDPA outputs at the action post-block; leave actual model path untouched."""
    original_post = model.mot._apply_post_with_optional_checkpoint
    original_step = model._denoise_action_with_video_cache
    absent = object()
    previous_post = model.mot.__dict__.get('_apply_post_with_optional_checkpoint', absent)
    previous_step = model.__dict__.get('_denoise_action_with_video_cache', absent)
    active = False
    layer_index = 0
    step_index = -1
    record = {'pre_cosine': [], 'gated_cosine': [], 'pre_norm': [],
              'gated_norm': [], 'pre_valid': [], 'gated_valid': [],
              'projection_decomposition_relative_error': []}

    def post(*args, **kwargs):
        nonlocal layer_index
        if active:
            layer = layer_index
            layer_index += 1
            if layer in LAYERS:
                block = kwargs['block']
                assert block is model.mot.mixtures['action'].blocks[layer]
                mixed = kwargs['mixed_slice']
                gate = kwargs['gate_msa']
                assert mixed.shape == (1, QUERIES, HEADS * 128)
                assert gate.ndim == 3 and gate.shape[0] == 1 and gate.shape[-1] == 1024
                weight = block.self_attn.o.weight
                assert weight.shape == (1024, HEADS * 128)
                # Each head has one slice of W_O. Bias belongs to the full projection,
                # and is deliberately assigned to no head.
                head_out = mixed.reshape(1, QUERIES, HEADS, 128).float()
                head_weight = weight.float().reshape(1024, HEADS, 128).permute(1, 2, 0)
                projected = torch.einsum('bqhd,hdo->bqho', head_out, head_weight)
                whole = F.linear(mixed.float(), weight.float(), bias=None)
                decomposition_error = (
                    torch.linalg.vector_norm(projected.sum(dim=2) - whole)
                    / torch.linalg.vector_norm(whole).clamp_min(1e-12))
                assert float(decomposition_error) < 1e-4
                record['projection_decomposition_relative_error'].append(
                    float(decomposition_error))
                gated = projected * gate.float().unsqueeze(2)
                for name, value in (('pre', projected), ('gated', gated)):
                    record[f'{name}_cosine'].append(cosine_matrix(value).detach().cpu().numpy())
                    norm = torch.linalg.vector_norm(value.float(), dim=-1)[0]
                    record[f'{name}_norm'].append(norm.detach().cpu().numpy())
                    record[f'{name}_valid'].append((norm > 1e-10).detach().cpu().numpy())
        return original_post(*args, **kwargs)

    def step(*args, **kwargs):
        nonlocal active, layer_index, step_index
        assert not active
        active = True
        layer_index = 0
        step_index += 1
        try:
            result = original_step(*args, **kwargs)
            assert layer_index == model.mot.num_layers == 30
            return result
        finally:
            active = False

    model.mot._apply_post_with_optional_checkpoint = post
    model._denoise_action_with_video_cache = step
    try:
        yield record
        assert step_index + 1 == STEPS
        assert all(len(values) == STEPS * len(LAYERS) for values in record.values())
    finally:
        if previous_post is absent:
            delattr(model.mot, '_apply_post_with_optional_checkpoint')
        else:
            model.mot._apply_post_with_optional_checkpoint = previous_post
        if previous_step is absent:
            delattr(model, '_denoise_action_with_video_cache')
        else:
            model._denoise_action_with_video_cache = previous_step


def archived_attention_cosine(archive: Path):
    with np.load(archive, allow_pickle=False) as arrays:
        p = arrays['p'][:, LAYERS]
        reference = arrays['reference_action'].copy()
    assert p.shape[:4] == (STEPS, len(LAYERS), HEADS, QUERIES)
    p_tensor = torch.from_numpy(np.transpose(p, (0, 1, 3, 2, 4)).copy()).to('cuda')
    unit = F.normalize(p_tensor.float(), dim=-1, eps=1e-12)
    similarity = torch.matmul(unit, unit.transpose(-1, -2))
    assert similarity.shape == (STEPS, len(LAYERS), QUERIES, HEADS, HEADS)
    return similarity.cpu().numpy(), reference


def run_state(model, state: dict, output: Path, frozen_manifest: dict):
    state_id = int(state['state_id'])
    kwargs = input_for_state(model, state, frozen_manifest)
    p_path = profile_archive(state_id)
    attn_cosine, reference = archived_attention_cosine(p_path)
    with torch.inference_mode(), observe_projected_heads(model) as record:
        action = model.infer_action(**kwargs)['action'].detach().cpu().float().numpy()
    assert np.array_equal(action, reference), f'Observer changed frozen action in state {state_id}'
    arrays = {name: np.stack(values).reshape((STEPS, len(LAYERS)) + np.asarray(values[0]).shape)
              for name, values in record.items()}
    for name in ('pre_cosine', 'gated_cosine'):
        assert arrays[name].shape == attn_cosine.shape
        assert np.isfinite(arrays[name]).all()
    for name in ('pre_norm', 'gated_norm'):
        assert arrays[name].shape == attn_cosine.shape[:-1]
        assert np.isfinite(arrays[name]).all()
    for name in ('pre_valid', 'gated_valid'):
        assert arrays[name].shape == attn_cosine.shape[:-1]
    assert arrays['projection_decomposition_relative_error'].shape == (STEPS, len(LAYERS))
    target = output / f'state_{state_id:03d}.npz'
    np.savez_compressed(target, state_id=state_id, task_index=state['task_index'],
                        episode_index=state['episode_index'], rollout_phase=state['rollout_phase'],
                        layers=np.asarray(LAYERS, dtype=np.int16), attention_cosine=attn_cosine,
                        **arrays)
    print(json.dumps({'state_id': state_id, 'bytes': target.stat().st_size,
                      'baseline_parity': 'bitwise', 'profile_archive_sha256': sha256(p_path)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--state-ids', nargs='+', type=int, required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    selected = set(args.state_ids)
    assert len(selected) == len(args.state_ids) and selected <= set(range(108))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    print('stage=output_created', flush=True)
    cohort = json.loads((ROOT / 'cohort_manifest.json').read_text())
    frozen = json.loads((ROOT / 'frozen_inputs_v1/FROZEN_INPUTS_COMPLETE.json').read_text())
    print('stage=model_init_start', flush=True)
    model, _ = make_model(output)
    print('stage=model_init_complete', flush=True)
    for state in cohort['states']:
        if state['state_id'] in selected:
            print(f"stage=state_start state_id={state['state_id']}", flush=True)
            run_state(model, state, output, frozen)
            print(f"stage=state_complete state_id={state['state_id']}", flush=True)
    (output / 'DIVERSITY_CAPTURE_COMPLETE.json').write_text(json.dumps({
        'state_ids': sorted(selected), 'layers': LAYERS, 'states': len(selected),
        'observer_parity': 'bitwise', 'attention_source': 'existing_RoboTwin_profile',
        'projected_source': 'original_BF16_SDPA_output_FP32_WO_head_slice',
        'projection_bias_assigned_to_heads': False, 'gate_applied': True,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
