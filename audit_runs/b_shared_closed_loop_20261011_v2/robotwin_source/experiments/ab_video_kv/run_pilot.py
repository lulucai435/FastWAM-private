"""Real RoboTwin frozen replay; calibration then a fixed six-method comparison."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from controls import (CheckedCollector, CheckedSelector, MODES, NULL_MAX, NULL_RMSE,
                      dense_snapshots, errors, file_hash, tensor_hash, validate_real_snapshots)
from summary import summarize, write_report
import controls
from fastwam.models.wan22.ab_select import save_prototypes

WORKTREE = Path(__file__).resolve().parents[2]
ROOT = WORKTREE.parent
BASE = Path('/data/code/FastWAM/audit_runs/head_aware_robotwin_20260929_v1')
FROZEN = BASE / 'frozen_inputs_v1'


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def append_csv(path, row):
    exists = path.exists()
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def forbidden(*args, **kwargs):
    raise RuntimeError('No simulator or environment rollout is permitted')


@torch.inference_mode()
def execute(output):
    import run_profile as replay
    import fastwam
    from omegaconf import OmegaConf
    assert str(Path(fastwam.__file__).resolve()).startswith(str(WORKTREE / 'src'))
    assert str(Path(replay.__file__).resolve()).startswith(str(WORKTREE / 'audit'))
    replay.make_dataset = replay.make_model_and_dataset = forbidden
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text())
    for path, expected in manifest['files'].items():
        assert file_hash(path) == expected, path
    for path, expected in manifest['assets'].items():
        assert file_hash(path) == expected, path
    manifest['checkpoint_verified_on_worker'] = True
    CHECKPOINT_SHA256 = manifest['checkpoint_sha256']
    catalog = json.loads((ROOT / 'INPUTS.json').read_text())
    frozen_manifest = json.loads((FROZEN / 'FROZEN_INPUTS_COMPLETE.json').read_text())
    calibration = [s for s in catalog['states'] if s['episode_rank'] == 0]
    confirmation = [s for s in catalog['states'] if s['episode_rank'] in (1, 2)]
    assert len(calibration) == 36 and len(confirmation) == 72
    assert {s['id'] for s in calibration}.isdisjoint({s['id'] for s in confirmation})
    state_metadata = []
    for state in catalog['states']:
        assert file_hash(state['file']) == state['observation_sha256']
        with np.load(state['file'], allow_pickle=False) as frozen:
            state_metadata.append({'id': state['id'], 'key': state['key'], 'episode_rank': state['episode_rank'],
                'input_sha256': state['observation_sha256'], 'noise_sha256': tensor_hash([torch.from_numpy(frozen['initial_noise'].copy())]),
                'prompt_sha256': __import__('hashlib').sha256(str(frozen['prompt'].item()).encode()).hexdigest(),
                'image_sha256': tensor_hash([torch.from_numpy(frozen['input_image'].copy())]),
                'proprio_sha256': tensor_hash([torch.from_numpy(frozen['proprio'].copy())])})
    manifest['states'] = state_metadata
    save(output / 'SOURCE_MANIFEST.json', manifest)
    for name, states in [('calibration', calibration), ('confirmation', confirmation)]:
        save(output / f'{name}_state_ids.json', [{'id':s['id'],'key':s['key'],'episode_rank':s['episode_rank'],'observation_sha256':s['observation_sha256']} for s in states])
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    print('stage=model_init_start', flush=True)
    model, cfg = replay.make_model(output)
    cfg.EVALUATION.action_horizon = 32
    cfg.EVALUATION.num_inference_steps = 10
    cfg.EVALUATION.sigma_shift = 5.0
    assert cfg.EVALUATION.replan_steps == 24
    OmegaConf.update(cfg, 'EVALUATION.compile_action_infer', False, force_add=True)
    OmegaConf.save(cfg, output / 'config.yaml', resolve=True)
    manifest['resolved_config_sha256'] = file_hash(output / 'config.yaml')
    manifest['resolved_config'] = OmegaConf.to_container(cfg, resolve=True)
    save(output / 'SOURCE_MANIFEST.json', manifest)
    assert (model.mot.num_layers, model.mot.num_heads, model.mot.attn_head_dim) == (30, 24, 128)
    model.mot._ab_selector = None
    model.mot._ab_query_collector = None
    print('stage=model_init_complete', flush=True)
    runtime = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
               'checkpoint_sha256': CHECKPOINT_SHA256, 'config_sha256': file_hash(output / 'config.yaml'),
               'H': 32, 'N': 10, 'E': 24, 'comparison_E': 10, 'compiled': False, 'training': False, 'rollouts': 0,
               'model_dtype': str(model.torch_dtype), 'state_shapes': {}}
    save(output / 'runtime.json', runtime)

    archived_references = {}
    archived_timesteps = {}
    sampling_references = {}

    def inputs(state):
        state_id = state['id']
        shard = state_id // 27
        archive = BASE / f'gpu_profile_full_s{shard:02d}' / 'raw_attention' / f'state_{state_id:03d}.npz'
        kw = replay.input_for_state(model, state, frozen_manifest)
        assert kw.pop('compile_action_infer') is False
        with np.load(archive, allow_pickle=False) as saved:
            archived_references[state_id] = saved['reference_action'].copy()
            archived_timesteps[state_id] = saved['timesteps'].copy()
            assert np.array_equal(saved['initial_noise'], kw['initial_noise'].numpy())
            assert str(saved['prompt'].item()) == kw['prompt']
        return kw

    def call(state, kw, selector=None, collector=None):
        assert selector is None or collector is None, 'Prototype calibration must be dense'
        assert model.mot._ab_selector is None and model.mot._ab_query_collector is None
        model.mot._ab_selector, model.mot._ab_query_collector = selector, collector
        try:
            result = model.infer_action(**kw, compile_action_infer=False)
            assert result['sampling']['actual_nfe'] == 10
            sampling = {}
            for name in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas'):
                value = result['sampling'][name]
                actual = np.asarray(value.detach().cpu().float().numpy() if isinstance(value, torch.Tensor) else value).copy()
                sampling[name] = actual
            assert np.array_equal(sampling['initial_noise'].reshape(-1), kw['initial_noise'].numpy().reshape(-1))
            assert np.array_equal(sampling['timesteps'].reshape(-1), archived_timesteps[state['id']].reshape(-1))
            if state['id'] not in sampling_references:
                assert selector is None, 'First replay must be dense'
                sampling_references[state['id']] = sampling
                append_csv(output / 'sampling_hashes.csv', {'state_id': state['id'], **{k: tensor_hash([torch.from_numpy(v)]) for k,v in sampling.items()}})
            else:
                for name, actual in sampling.items():
                    assert np.array_equal(actual, sampling_references[state['id']][name]), f'Sampling drift: {name}'
            action = result['action'].detach().cpu().float().numpy().copy()
            assert action.shape == (32, 14) and np.isfinite(action).all(), 'NaN/Inf action'
            if selector is not None:
                selector.validate_complete()
            return action
        finally:
            model.mot._ab_selector = None
            model.mot._ab_query_collector = None

    def check_null(state, baseline, action, label, keep):
        result = errors(baseline, action)
        append_csv(output / 'null_controls.csv', {'state_id': state['id'], 'label': label, 'keep': keep, **result})
        assert result['h32_rmse'] <= NULL_RMSE and result['e24_max_abs'] <= NULL_MAX, f'Null deviation: {label} {result}'

    collector = CheckedCollector()
    snapshots = None
    for state in calibration:
        kw = inputs(state)
        before = list(collector.calls)
        context = dense_snapshots(model) if snapshots is None else nullcontext(None)
        with context as trace:
            baseline = call(state, kw, collector=collector)
        assert [a - b for a, b in zip(collector.calls, before)] == [10] * 30
        check_null(state, archived_references[state['id']], baseline, 'dense_collector_vs_archived_eager', controls.VIDEO_TOKENS)
        if snapshots is None:
            assert trace['calls'] == 300 and len(trace['shapes']) == 30
            assert controls.VIDEO_TOKENS == 120, 'Observed token count differs; review protocol before continuing'
            runtime['video_tokens'] = controls.VIDEO_TOKENS
            runtime['action_dim'] = 14
            snapshots = trace['snapshots']
            torch.save(snapshots, output / 'real_qkv_snapshots.pt')
            save(output / 'runtime_shapes.json', trace['shapes'])
            plain = call(state, kw)
            check_null(state, plain, baseline, 'collector_vs_plain_eager', 120)
            null = call(state, kw, CheckedSelector(mode='full', keep=60, num_heads=24))
            check_null(state, plain, null, 'full_selector_vs_plain_eager', 60)
        print(json.dumps({'stage': 'calibration', 'state_id': state['id'], 'calls_per_layer': collector.calls[0]}), flush=True)
    assert collector.calls == [360] * 30 and all(x > 0 for x in collector.seen)
    prototypes = collector.fit(n_prototypes=4, iterations=10)
    assert prototypes.shape == (30, 24, 4, 128) and torch.isfinite(prototypes).all()
    prototype_path = output / 'calibration_query_prototypes.pt'
    save_prototypes(prototype_path, prototypes, collector)
    prototype_hash = file_hash(prototype_path)
    save(output / 'calibration_query_prototypes.metadata.json', {
        **collector.metadata(), 'seed': 3407, 'n_prototypes': 4, 'iterations': 10,
        'calls_per_layer': collector.calls, 'sha256': prototype_hash,
        'calibration_state_ids': [s['id'] for s in calibration], 'frozen_before_heldout': True,
        'state_manifest_sha256': file_hash(output / 'calibration_state_ids.json')})
    control_rows = validate_real_snapshots(snapshots, prototypes, 60)
    save(output / 'real_qkv_controls.json', {'source': 'real calibration-state QKV, layers 0/15/29, first denoising step', 'rows': control_rows})
    print('stage=calibration_and_real_controls_complete', flush=True)

    rows, summaries = [], []
    full_indices = [torch.arange(controls.VIDEO_TOKENS).reshape(1, 1, -1).expand(1, 24, -1) for _ in range(30)]
    full_mask_hash = tensor_hash(full_indices)
    (output / 'actions_and_masks').mkdir()
    budgets = [60, 30]
    for keep in budgets:
        assert file_hash(prototype_path) == prototype_hash
        if keep != 60:
            control_rows.extend(validate_real_snapshots(snapshots, prototypes, keep))
            save(output / 'real_qkv_controls.json', {'source': 'real calibration-state QKV', 'rows': control_rows})
        for position, state in enumerate(confirmation):
            kw = inputs(state)
            baseline = call(state, kw)
            check_null(state, archived_references[state['id']], baseline, 'confirmation_plain_vs_archived_eager', keep)
            identity = {'suite': state['key'][0], 'task': state['key'][1], 'episode': state['key'][2],
                        'state_id': state['id'], 'plan_index': state['key'][3], 'episode_rank': state['episode_rank'], 'keep': keep}
            predictions = [('Full', baseline, None)]
            for mode in MODES:
                kwargs = dict(mode=mode, keep=keep, num_heads=24, alpha=.5, seed=73519,
                              prototypes=prototypes if mode.startswith('B') else None)
                selector = CheckedSelector(**kwargs)
                changed = call(state, kw, selector)
                if mode == 'full':
                    check_null(state, baseline, changed, 'confirmation_full_selector_vs_plain_eager', keep)
                else:
                    predictions.append(('Random' if mode == 'random' else mode, changed, selector))
                if position == 0:
                    timed = CheckedSelector(**kwargs)
                    timed.timing = True
                    repeat = call(state, kw, timed)
                    check_null(state, changed, repeat, f'{mode}_timing_repeat', keep)
                    append_csv(output / 'selection_cost.csv', {**identity, 'method': mode, 'warmup_replays': 1,
                        **timed.cost, 'scope': '30 layers x 10 steps; gather includes mask/layout; CUDA synchronized eager diagnostic; checks excluded where separately bracketed'})
                    runtime['state_shapes'][f'{keep}:{mode}'] = selector.shapes
            for method, action, selector in predictions:
                mask_hash = selector.mask_hash if selector else full_mask_hash
                row = {'method': method, **identity, **errors(baseline, action),
                       'selection_count': keep if selector else controls.VIDEO_TOKENS, 'mask_hash': mask_hash,
                       'prototype_sha256': prototype_hash if method.startswith('B') else '',
                       'normalized_action_abs_gt_1_count': int((np.abs(action) > 1).sum()),
                       'normalized_gripper_abs_ge_1_count': int((np.abs(action[:, [6, 13]]) >= 1).sum())}
                rows.append(row)
                append_csv(output / 'frozen_action_errors.csv', row)
                arrays = {'action': action, 'baseline': baseline}
                arrays['selected_video_indices'] = np.stack([x.cpu().numpy() for x in (selector.indices if selector else full_indices)])
                np.savez_compressed(output / 'actions_and_masks' / f"k{keep}_{method}_s{state['id']:03d}.npz", **arrays)
                if row['normalized_action_abs_gt_1_count'] or row['normalized_gripper_abs_ge_1_count']:
                    with (output / 'FAILURES.md').open('a') as stream:
                        stream.write(f"- Range/saturation diagnostic: keep={keep}, method={method}, state={state['id']}, action abs>1 count={row['normalized_action_abs_gt_1_count']}, gripper abs>=1 count={row['normalized_gripper_abs_ge_1_count']}. Normalized coordinates; this alone does not establish physical saturation.\n")
            save(output / 'PROGRESS.json', {'keep': keep, 'completed_states': position + 1, 'total': 72, 'rows': len(rows)})
            print(json.dumps({'stage': 'confirmation', **identity, 'methods': 6}), flush=True)
        result = summarize(rows, keep)
        summaries.append(result)
        save(output / 'summary.json', {'retentions': summaries})
        write_report(output, summaries)
    assert len(rows) == len(budgets) * 72 * 6
    assert file_hash(prototype_path) == prototype_hash
    save(output / 'runtime.json', runtime)
    with (output / 'FAILURES.md').open('a') as stream:
        stream.write('\nCompleted: no failed null/sham, missing-Q, mask-intersection, NaN/Inf or real-QKV consistency checks. Range diagnostics above are reported separately.\n')
    save(output / 'COMPLETE.json', {'status': 'complete', 'calibration_states': 36, 'confirmation_states': 72,
         'split': 'reused episode holdout', 'retentions': budgets, 'rows': len(rows),
         'prototype_sha256': prototype_hash, 'compiled': False, 'training': False, 'rollouts': 0,
         'source_manifest_sha256': file_hash(output / 'SOURCE_MANIFEST.json')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'PROTOCOL.md').write_text((ROOT / 'PROTOCOL.md').read_text())
    (output / 'FAILURES.md').write_text('# Failure and range diagnostics\n\nChecks are pending until COMPLETE.json exists. Any error below is a real failure; no thresholds are adjusted after outcomes.\n\n')
    try:
        execute(output)
    except BaseException:
        with (output / 'FAILURES.md').open('a') as stream:
            stream.write('\n## Run failed\n\n```\n' + traceback.format_exc() + '\n```\n')
        raise


if __name__ == '__main__':
    main()
