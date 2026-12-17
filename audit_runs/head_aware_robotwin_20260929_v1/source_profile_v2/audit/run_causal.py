"""Paired RoboTwin Action-DiT modality-edge causal interventions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from attention_hooks import audit_attention
from run_profile import make_model


SINGLE_FIELDS = ('state_id', 'task_index', 'episode_index', 'rollout_phase',
                 'candidate_group', 'candidate_layer', 'candidate_head',
                 'test_kind', 'target_layer', 'target_head', 'removed_modality',
                 'edge_role', 'denoise_step', 'timestep', 'rmse', 'cosine',
                 'l2', 'relative_l2')
FULL_FIELDS = ('state_id', 'task_index', 'episode_index', 'rollout_phase',
               'candidate_group', 'candidate_layer', 'candidate_head',
               'test_kind', 'target_layer', 'target_head', 'removed_modality',
               'edge_role', 'whole_rmse', 'whole_l2', 'whole_relative_l2',
               'left_arm_rmse', 'left_gripper_rmse', 'right_arm_rmse',
               'right_gripper_rmse')
STEPS = (0, 5, 9)


def metrics(reference, changed):
    a = np.asarray(reference, dtype=np.float64).ravel()
    b = np.asarray(changed, dtype=np.float64).ravel()
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    difference = b - a
    l2 = np.linalg.norm(difference)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    return dict(rmse=float(np.sqrt(np.mean(difference ** 2))),
                l2=float(l2), relative_l2=float(l2 / max(norm_a, 1e-12)),
                cosine=float(np.dot(a, b) / max(norm_a * norm_b, 1e-12)))


def load_candidates(profile):
    result = []
    for group in ('video', 'action', 'mixed'):
        payload = json.loads((profile / f'candidate_{group}_heads.json').read_text())
        assert payload['selection'] == group and len(payload['heads']) <= 5
        for item in payload['heads']:
            result.append(dict(group=group, layer=int(item['layer']), head=int(item['head']),
                               specialization=float(item['specialization_median'])))
    assert result and len({(x['layer'], x['head']) for x in result}) == len(result)
    return result


def random_controls(candidates, num_heads=24):
    rng = random.Random(20260929)
    occupied = {(x['layer'], x['head']) for x in candidates}
    mapping = {}
    for item in candidates:
        choices = [h for h in range(num_heads) if (item['layer'], h) not in occupied]
        assert choices
        mapping[f"{item['layer']}:{item['head']}"] = {
            'layer': item['layer'], 'head': rng.choice(choices),
            'matching': 'same layer, one head, same removed modality edge',
        }
    return mapping


def edge_role(group, removed):
    if group == 'mixed':
        return 'mixed_control'
    return 'preferred' if group == removed else 'nonpreferred'


def state_kwargs(archive, device, dtype):
    return dict(prompt=str(archive['prompt'].item()),
                input_image=torch.from_numpy(archive['input_image'].copy()).to(device=device, dtype=dtype),
                proprio=torch.from_numpy(archive['proprio'].copy()).to(device=device, dtype=dtype),
                action_horizon=32, num_inference_steps=10, sigma_shift=5.0,
                text_cfg_scale=1.0, negative_prompt='', rand_device='cpu',
                initial_noise=torch.from_numpy(archive['initial_noise'].copy()),
                tiled=False, compile_action_infer=False,
                return_sampling_metadata=True)


def rows_for_state(model, profile, state, candidates, controls):
    state_id = int(state['state_id'])
    with np.load(profile / 'raw_attention' / f'state_{state_id:03d}.npz',
                 allow_pickle=False) as archive:
        kwargs = state_kwargs(archive, model.device, model.torch_dtype)
        stored_reference = archive['reference_action'].copy()
    with torch.inference_mode():
        with audit_attention(model, capture_step_inputs=STEPS) as baseline_trace:
            baseline = model.infer_action(**kwargs)['action'].detach().cpu().float().numpy()
    assert np.allclose(baseline, stored_reference, atol=1e-5, rtol=1e-5), (
        'The causal baseline differs from the profiled frozen state', state_id)
    assert [x['denoise_step'] for x in baseline_trace['step_inputs']] == list(STEPS)
    singles, fulls = [], []
    cache = {}
    for candidate in candidates:
        key = f"{candidate['layer']}:{candidate['head']}"
        control = controls[key]
        for removed in ('video', 'action'):
            for test_kind, target in (('candidate', candidate), ('random_matched', control)):
                target_key = (int(target['layer']), int(target['head']), removed)
                if target_key not in cache:
                    single = []
                    for payload, reference_velocity in zip(
                            baseline_trace['step_inputs'], baseline_trace['velocity']):
                        replay = {k: v for k, v in payload.items() if k != 'denoise_step'}
                        with torch.inference_mode(), audit_attention(model, remove=target_key):
                            changed_velocity = model._denoise_action_with_video_cache(**replay)
                        values = metrics(reference_velocity.detach().cpu().float().numpy(),
                                         changed_velocity.detach().cpu().float().numpy())
                        single.append(dict(denoise_step=payload['denoise_step'],
                                           timestep=float(payload['timestep_action'].flatten()[0]),
                                           **values))
                    with torch.inference_mode(), audit_attention(model, remove=target_key):
                        changed_action = model.infer_action(**kwargs)['action'].detach().cpu().float().numpy()
                    whole = metrics(baseline, changed_action)
                    splits = {'left_arm': slice(0, 6), 'left_gripper': slice(6, 7),
                              'right_arm': slice(7, 13), 'right_gripper': slice(13, 14)}
                    errors = {f'{name}_rmse': metrics(baseline[:, sl], changed_action[:, sl])['rmse']
                              for name, sl in splits.items()}
                    cache[target_key] = (single, dict(whole_rmse=whole['rmse'],
                        whole_l2=whole['l2'], whole_relative_l2=whole['relative_l2'], **errors))
                single, full = cache[target_key]
                common = dict(state_id=state_id, task_index=state['task_index'],
                    episode_index=state['episode_index'], rollout_phase=state['rollout_phase'],
                    candidate_group=candidate['group'], candidate_layer=candidate['layer'],
                    candidate_head=candidate['head'], test_kind=test_kind,
                    target_layer=target['layer'], target_head=target['head'],
                    removed_modality=removed, edge_role=edge_role(candidate['group'], removed))
                singles.extend(dict(common, **item) for item in single)
                fulls.append(dict(common, **full))
    return singles, fulls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--state-ids', nargs='*', type=int)
    args = parser.parse_args()
    assert torch.cuda.is_available(), 'A CUDA worker is required'
    torch.set_num_threads(8)
    profile = args.profile_output.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    complete = json.loads((profile / 'PROFILE_COMPLETE.json').read_text())
    assert len(complete['state_ids']) == 108
    profile_metadata_path = profile / 'run_metadata.json'
    assert profile_metadata_path.is_file()
    profile_metadata_sha256 = hashlib.sha256(profile_metadata_path.read_bytes()).hexdigest()
    manifest = json.loads((Path(__file__).resolve().parent / 'cohort_manifest.json').read_text())
    selected = set(complete['state_ids']) if args.state_ids is None else set(args.state_ids)
    assert selected and selected <= set(complete['state_ids'])
    candidates = load_candidates(profile)
    controls = random_controls(candidates)
    (output / 'random_controls.json').write_text(json.dumps(controls, indent=2) + '\n')
    model, _cfg = make_model(output)
    with (output / 'single_forward_intervention.csv').open('w', newline='') as single_file, \
         (output / 'full_denoise_intervention.csv').open('w', newline='') as full_file:
        single_writer = csv.DictWriter(single_file, fieldnames=SINGLE_FIELDS)
        full_writer = csv.DictWriter(full_file, fieldnames=FULL_FIELDS)
        single_writer.writeheader(); full_writer.writeheader()
        for state in manifest['states']:
            if state['state_id'] not in selected:
                continue
            singles, fulls = rows_for_state(model, profile, state, candidates, controls)
            single_writer.writerows(singles); full_writer.writerows(fulls)
            single_file.flush(); full_file.flush()
            print(json.dumps({'state_id': state['state_id'], 'single_rows': len(singles),
                              'full_rows': len(fulls)}), flush=True)
    (output / 'CAUSAL_COMPLETE.json').write_text(json.dumps({
        'state_ids': sorted(selected), 'candidate_heads': len(candidates),
        'profile_run_metadata_sha256': profile_metadata_sha256,
        'single_rows': len(selected) * len(candidates) * 2 * 2 * len(STEPS),
        'full_rows': len(selected) * len(candidates) * 2 * 2,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
