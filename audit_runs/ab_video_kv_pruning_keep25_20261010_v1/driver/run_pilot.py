"""Real LIBERO frozen replay; calibration then a fixed six-method comparison."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import traceback
import shutil

import numpy as np
import torch

from controls import (CheckedCollector, CheckedSelector, MODES, NULL_MAX, NULL_RMSE,
                      dense_snapshots, errors, file_hash, tensor_hash, validate_real_snapshots)
from summary import next_keep, summarize, write_report
from fastwam.models.wan22.ab_select import load_prototypes

WORKTREE = Path('/data/code/FastWAM/audit_runs/ab_video_kv_pruning_20261010_v1/worktree')
ROOT = Path(__file__).resolve().parents[1]
PRIOR = Path('/data/code/FastWAM/audit_runs/ab_video_kv_pruning_20261010_v1/results_v1')
ASSETS = Path('/data/code/FastWAM/audit_runs/fixed_n_closed_loop_20260917_assets')
OLD_RESULTS = Path('/data/code/FastWAM/audit_runs/action_video_heads_20260926_v1/results_v1')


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
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    import eval_libero_single as evaluator
    import fastwam
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    assert str(Path(fastwam.__file__).resolve()).startswith(str(WORKTREE / 'src'))
    assert str(Path(evaluator.__file__).resolve()).startswith(str(WORKTREE))
    evaluator.get_libero_env = evaluator.run_single_episode = forbidden
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text())
    for rel, expected in manifest['files'].items():
        assert file_hash(ROOT / rel) == expected, rel
    assert file_hash(ROOT / 'INPUTS.json') == manifest['inputs_sha256']
    checkpoint = ASSETS / 'libero_uncond_2cam224.pt'
    stats = ASSETS / 'libero_uncond_2cam224_dataset_stats.json'
    assert file_hash(checkpoint) == CHECKPOINT_SHA256
    assert file_hash(stats) == STATS_SHA256
    for name, expected in PRETRAINED_ASSETS.items():
        assert file_hash(ASSETS / name) == expected, name
    manifest['checkpoint_verified_on_worker'] = True
    save(output / 'SOURCE_MANIFEST.json', manifest)
    catalog = json.loads((ROOT / 'INPUTS.json').read_text())
    calibration = [s for s in catalog['states'] if s['key'][2] == 0]
    confirmation = [s for s in catalog['states'] if s['key'][2] in (1, 2)]
    assert len(calibration) == 36 and len(confirmation) == 72
    assert {s['id'] for s in calibration}.isdisjoint({s['id'] for s in confirmation})
    for state in catalog['states']:
        assert file_hash(state['file']) == state['observation_sha256']
    save(output / 'calibration_state_ids.json', [{'id': s['id'], 'key': s['key'], 'observation_sha256': s['observation_sha256']} for s in calibration])
    save(output / 'confirmation_state_ids.json', [{'id': s['id'], 'key': s['key'], 'observation_sha256': s['observation_sha256']} for s in confirmation])
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    with initialize_config_dir(config_dir=str(WORKTREE / 'configs'), version_base=None):
        cfg = compose(config_name='sim_libero', overrides=[
            'task=libero_uncond_2cam224_1e-4', f'ckpt={checkpoint}',
            f'EVALUATION.dataset_stats_path={stats}', f'EVALUATION.output_dir={output}',
            'EVALUATION.num_inference_steps=10', 'EVALUATION.sigma_shift=5.0',
            'EVALUATION.compile_action_infer=false', 'EVALUATION.action_horizon=32',
            'EVALUATION.replan_steps=10',
            'EVALUATION.visualize_future_video=false', 'AUDIT.enabled=false', 'FUTURE_PRIOR.enabled=false'])
    OmegaConf.save(cfg, output / 'config.yaml', resolve=True)
    manifest['resolved_config_sha256'] = file_hash(output / 'config.yaml')
    manifest['resolved_config'] = OmegaConf.to_container(cfg, resolve=True)
    save(output / 'SOURCE_MANIFEST.json', manifest)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    print('stage=model_init_start', flush=True)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    evaluator._load_model_checkpoint(model, str(checkpoint))
    model = model.to('cuda').eval()
    assert (model.mot.num_layers, model.mot.num_heads, model.mot.attn_head_dim) == (30, 24, 128)
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(stats)))
    model.mot._ab_selector = None
    model.mot._ab_query_collector = None
    print('stage=model_init_complete', flush=True)
    runtime = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
               'checkpoint_sha256': CHECKPOINT_SHA256, 'config_sha256': file_hash(output / 'config.yaml'),
               'H': 32, 'N': 10, 'E': 10, 'compiled': False, 'training': False, 'rollouts': 0,
               'model_dtype': str(model.torch_dtype), 'state_shapes': {}}
    save(output / 'runtime.json', runtime)

    def inputs(state):
        with np.load(state['file'], allow_pickle=False) as data:
            images = {k.removeprefix('image_'): data[k].copy() for k in data.files if k.startswith('image_')}
            proprio = torch.from_numpy(data['normalized_proprio'].copy())
        height, width = map(int, cfg.data.train.video_size)
        image = evaluator._images_to_model_input(images, cfg, processor, width, height, 'cuda', model.torch_dtype)
        return dict(prompt=evaluator.DEFAULT_PROMPT.format(task=state['instruction']), input_image=image,
                    proprio=proprio, action_horizon=32, num_inference_steps=10, sigma_shift=5., seed=None,
                    initial_noise=torch.tensor(state['expected']['initial_noise'], dtype=torch.float32),
                    rand_device='cpu', tiled=False, return_sampling_metadata=True)

    def call(state, kw, selector=None, collector=None):
        assert selector is None or collector is None, 'Prototype calibration must be dense'
        assert model.mot._ab_selector is None and model.mot._ab_query_collector is None
        model.mot._ab_selector, model.mot._ab_query_collector = selector, collector
        try:
            result = model.infer_action(**kw, compile_action_infer=False)
            assert result['sampling']['actual_nfe'] == 10
            for name in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas'):
                value = result['sampling'][name]
                actual = np.asarray(value.cpu() if isinstance(value, torch.Tensor) else value)
                expected = np.asarray(state['expected'][name], dtype=actual.dtype)
                assert np.array_equal(actual.reshape(-1), expected.reshape(-1)), f'Saved replay mismatch: {name}'
            action = result['action'].detach().cpu().float().numpy().copy()
            assert action.shape == (32, 7) and np.isfinite(action).all(), 'NaN/Inf action'
            if selector is not None:
                selector.validate_complete()
            return action
        finally:
            model.mot._ab_selector = None
            model.mot._ab_query_collector = None

    def check_null(state, baseline, action, label, keep):
        result = errors(baseline, action)
        append_csv(output / 'null_controls.csv', {'state_id': state['id'], 'label': label, 'keep': keep, **result})
        assert result['h32_rmse'] <= NULL_RMSE and result['e10_max_abs'] <= NULL_MAX, f'Null deviation: {label} {result}'

    # Reuse the exact prototypes frozen before the original held-out run.
    prototype_path = output / 'calibration_query_prototypes.pt'
    for name in ('calibration_query_prototypes.pt', 'calibration_query_prototypes.metadata.json',
                 'real_qkv_snapshots.pt', 'runtime_shapes.json'):
        shutil.copyfile(PRIOR / name, output / name)
    prototype_hash = file_hash(prototype_path)
    prior_complete = json.loads((PRIOR / 'COMPLETE.json').read_text())
    assert prototype_hash == prior_complete['prototype_sha256']
    prototypes, prototype_metadata = load_prototypes(prototype_path)
    assert prototypes.shape == (30, 24, 4, 128) and torch.isfinite(prototypes).all()
    assert prototype_metadata['seen_per_layer'] == [1440] * 30
    detailed_metadata = json.loads((output / 'calibration_query_prototypes.metadata.json').read_text())
    assert detailed_metadata['calls_per_layer'] == [360] * 30
    assert detailed_metadata['calibration_state_ids'] == [s['id'] for s in calibration]
    assert detailed_metadata['frozen_before_heldout']
    save(output / 'PROTOTYPE_REUSE.json', {'prior_job': 'pt-f2wtjydi',
         'source': str(PRIOR), 'sha256': prototype_hash, 'recalibrated': False})
    snapshots = torch.load(output / 'real_qkv_snapshots.pt', map_location='cpu', weights_only=True)
    control_rows = validate_real_snapshots(snapshots, prototypes, 25)
    save(output / 'real_qkv_controls.json', {'source': 'Original real calibration-state QKV, layers 0/15/29; reused unchanged', 'rows': control_rows})
    print('stage=prototype_reuse_and_real_controls_complete', flush=True)

    rows = []
    summaries = [s for s in json.loads((PRIOR / 'summary.json').read_text())['retentions'] if s['keep'] == 49]
    assert len(summaries) == 1
    full_indices = [torch.arange(98).reshape(1, 1, 98).expand(1, 24, 98) for _ in range(30)]
    full_mask_hash = tensor_hash(full_indices)
    (output / 'actions_and_masks').mkdir()
    budgets = [25]
    for keep in budgets:
        assert file_hash(prototype_path) == prototype_hash
        if keep != 25:
            control_rows.extend(validate_real_snapshots(snapshots, prototypes, keep))
            save(output / 'real_qkv_controls.json', {'source': 'real calibration-state QKV', 'rows': control_rows})
        for position, state in enumerate(confirmation):
            kw = inputs(state)
            baseline = call(state, kw)
            with np.load(OLD_RESULTS / 'states' / f"{state['id']:04d}.npz", allow_pickle=False) as archive:
                check_null(state, archive['eager'], baseline, 'confirmation_plain_vs_archived_eager', keep)
            identity = {'suite': state['key'][0], 'task': state['key'][1], 'episode': state['key'][2],
                        'state_id': state['id'], 'plan_index': state['key'][3], 'keep': keep}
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
                       'selection_count': keep if selector else 98, 'mask_hash': mask_hash,
                       'prototype_sha256': prototype_hash if method.startswith('B') else '',
                       'normalized_action_abs_gt_1_count': int((np.abs(action) > 1).sum()),
                       'normalized_gripper_abs_ge_1_count': int((np.abs(action[:, 6]) >= 1).sum())}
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
    with (PRIOR / 'frozen_action_errors.csv').open() as stream:
        prior_rows = [r for r in csv.DictReader(stream) if r['keep'] == '49']
    assert len(prior_rows) == 432
    for row in prior_rows + rows:
        append_csv(output / 'combined_keep49_keep25_errors.csv', row)
    save(output / 'RESULT_PROVENANCE.json', {'keep49': {'source': str(PRIOR), 'job': 'pt-f2wtjydi', 'reused': True},
         'keep25': {'source': str(output), 'reused': False}, 'protocol_amendment': 'User explicitly requested keep25 after seeing keep49/74; no automatic retention gate applied.'})
    with (output / 'FAILURES.md').open('a') as stream:
        stream.write('\nCompleted: no failed null/sham, missing-Q, mask-intersection, NaN/Inf or real-QKV consistency checks. Range diagnostics above are reported separately.\n')
    save(output / 'COMPLETE.json', {'status': 'complete', 'calibration_states': 36, 'calibration_reused': True, 'new_calibration_calls': 0, 'confirmation_states': 72,
         'split': 'reused episode holdout', 'retentions': budgets, 'rows': len(rows),
         'prototype_sha256': prototype_hash, 'compiled': False, 'training': False, 'rollouts': 0,
         'combined_retention_rows': 864, 'source_manifest_sha256': file_hash(output / 'SOURCE_MANIFEST.json')})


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
