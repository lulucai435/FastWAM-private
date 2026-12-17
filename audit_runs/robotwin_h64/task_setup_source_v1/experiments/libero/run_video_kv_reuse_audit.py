"""Finite offline audit on saved E10 observations. Never creates an environment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from video_kv_reuse_audit import SAMPLERS, SIGNALS, build_catalog, kv_drift, latent_drift, sha256
from video_kv_reuse_runtime import OfflineKVAdapter, serializable_call, verify_paired
from analyze_video_kv_reuse_audit import SAME_KV_TOLERANCE, verify_row


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def forbid_environment(*args, **kwargs):
    raise RuntimeError('Environment execution is forbidden in the offline KV audit')


def verify_manifest(directory, name='MANIFEST.json', digest_key='sha256'):
    manifest = json.loads((directory / name).read_text())
    if digest_key == 'sha256':
        digest = hashlib.sha256(json.dumps(manifest['files'], sort_keys=True).encode()).hexdigest()
        assert digest == manifest[digest_key]
    for item in manifest['files']:
        path = directory / item['path']
        assert path.resolve().is_relative_to(directory.resolve())
        assert sha256(path) == item['sha256'], str(path)
    return manifest[digest_key]


def equal_cache(a, b):
    assert a.key == b.key
    assert torch.equal(a.latent, b.latent)
    assert len(a.k) == len(b.k) == len(a.v) == len(b.v)
    for x, y in zip((*a.k, *a.v), (*b.k, *b.v)):
        assert torch.equal(x, y), 'The same observation produced different Video KV'


def paired_calls(adapter, predict, key, previous, wrong, *, reverse=False, warmup=False):
    """Eight calls per transition: two fixed samplers × four prescribed KV modes."""
    assert previous.key[:3] == tuple(key[:3]) and previous.key[3] + 1 == key[3]
    assert wrong.key[:2] != tuple(key[:2])
    records, fresh_cache = {}, None
    for sampler in SAMPLERS:
        order = ['reuse', 'fresh', 'same', 'wrong'] if reverse else ['fresh', 'reuse', 'same', 'wrong']
        results = {}
        for mode in order:
            replacement = (previous if mode == 'reuse' else wrong if mode == 'wrong'
                           else results['fresh']['cache'] if mode == 'same' else None)
            results[mode] = adapter.call(predict, key=key, sampler=sampler, replacement=replacement,
                previous_latent=previous.latent if mode == 'reuse' else None, warmup=warmup)
            if replacement is not None:
                # Proof of actual substituted tensor contents, not just source labels.
                equal_cache(results[mode]['cache'], replacement)
        for mode in ('reuse', 'same', 'wrong'):
            verify_paired(results['fresh'], results[mode])
        assert (results['fresh']['action'] - results['same']['action']).abs().max() <= SAME_KV_TOLERANCE
        if fresh_cache is None:
            fresh_cache = results['fresh']['cache']
        else:
            equal_cache(fresh_cache, results['fresh']['cache'])
        records[sampler] = dict(order=order, calls={m: serializable_call(r) for m, r in results.items()})
        del results
    drift = latent_drift(fresh_cache.latent, previous.latent).cpu().tolist()
    return dict(samplers=records, latent_drift=dict(zip(SIGNALS, drift)),
                kv_drift=kv_drift((fresh_cache.k, fresh_cache.v), (previous.k, previous.v))), fresh_cache


def collect(adapter, catalog, make_predict, output, runtime):
    """Streaming collection; at most twelve persistent wrong-task donor caches."""
    states = {tuple(s['key']): s for s in catalog['states']}
    transition0 = catalog['transitions'][0]
    setup_records, warmup_records = [], []

    def prepare(key, *, warmup=False, purpose='episode_initial'):
        predict, _ = make_predict(states[tuple(key)])
        r = adapter.call(predict, key=key, sampler='zero_n1_s050', warmup=warmup)
        record = dict(key=list(key), purpose=purpose, counts=r['counts'], timing=r['timing'],
                      compile_graphs_delta=r['compile_graphs_delta'])
        (warmup_records if warmup else setup_records).append(record)
        return r['cache']

    print('OFFLINE_WARMUP_BEGIN', flush=True)
    old = prepare(transition0['previous'], warmup=True, purpose='warmup_previous')
    wrong = prepare(transition0['wrong_donor'], warmup=True, purpose='warmup_wrong')
    predict, _ = make_predict(states[tuple(transition0['current'])])
    for repeat in range(3):
        paired, _ = paired_calls(adapter, predict, transition0['current'], old, wrong,
                                  reverse=bool(repeat % 2), warmup=True)
        for sampler, group in paired['samplers'].items():
            for mode, call in group['calls'].items():
                warmup_records.append(dict(sampler=sampler, mode=mode, repeat=repeat,
                    counts=call['counts'], timing=call['timing'], compile_graphs_delta=call['compile_graphs_delta']))
    del old, wrong, paired
    from torch._dynamo.utils import counters
    runtime['warmup'] = warmup_records
    runtime['compiled_graphs_after_warmup'] = int(counters['stats'].get('unique_graphs', 0))
    save(output / 'runtime.json', runtime)

    donor_keys = sorted({tuple(t['wrong_donor']) for t in catalog['transitions']})
    assert len(donor_keys) == 12
    donors = {key: prepare(key, purpose='wrong_task_donor_and_episode0_initial') for key in donor_keys}
    inventory, previous = [], None
    for index, transition in enumerate(catalog['transitions']):
        key, previous_key = tuple(transition['current']), tuple(transition['previous'])
        if previous is None or previous.key[:3] != previous_key[:3]:
            previous = donors[previous_key] if previous_key in donors else prepare(previous_key)
        assert previous.key == previous_key
        state = states[key]
        predict, proprio = make_predict(state)
        record, current = paired_calls(adapter, predict, key, previous, donors[tuple(transition['wrong_donor'])],
                                       reverse=bool(index % 2))
        record.update(transition, observation_sha256=state['observation_sha256'])
        verify_row(record, transition, state, layers=runtime['layer_count'], dtype=adapter.model.torch_dtype,
                   proprio=proprio, prompt=runtime['prompt_template'].format(task=state['instruction']))
        path = output / 'transitions' / f'{index:04d}.json'
        save(path, record)
        inventory.append(dict(current=list(key), file=str(path.relative_to(output)), sha256=sha256(path)))
        save(output / 'PROGRESS.json', dict(completed=len(inventory), expected=522, last_current=list(key)))
        print(f'OFFLINE_TRANSITION {len(inventory)}/522 {list(key)}', flush=True)
        previous = current
    assert len(inventory) == 522 and len(setup_records) == 36
    runtime['cache_setup'] = setup_records
    runtime['evaluated_planner_calls'] = 522 * 2 * 4
    runtime['evaluated_action_nfe'] = 522 * (10 + 1) * 4
    runtime['cache_setup_planner_calls'] = len(setup_records)
    runtime['cache_setup_action_nfe'] = sum(r['counts']['action'] for r in setup_records)
    runtime['warmup_planner_calls'] = len(warmup_records)
    runtime['warmup_action_nfe'] = sum(r['counts']['action'] for r in warmup_records)
    save(output / 'runtime.json', runtime)
    save(output / 'COLLECTION_COMPLETE.json', dict(transitions=inventory, runtime_sha256=sha256(output / 'runtime.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'assets', 'shared', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--accept-implicit-proprio', action='store_true', required=True)
    args = parser.parse_args()
    assert args.accept_implicit_proprio
    harness = Path(__file__).resolve().parent
    assert (harness / 'INTERPRETATION_AUTHORIZATION.md').is_file()
    assert not args.output.exists(), 'Never overwrite an earlier attempt'
    harness_sha = verify_manifest(harness)
    shared_sha = verify_manifest(args.shared)
    assert shared_sha == 'a04f83947a895cf79e093a5624816e27d8e3151e141c40bcd26be4bff51ffe20'
    source_sha = verify_manifest(args.source, 'SOURCE_MANIFEST.json', 'content_sha256')
    assert source_sha == 'c73d737887edf870752086a491479cb6c477a85afc0a2710eacdeeab79ed12bb'
    catalog = build_catalog(args.shared)
    import eval_libero_single as evaluator
    import run_previous_action_refinement as previous_helpers
    assert Path(evaluator.__file__).resolve().is_relative_to(args.source.resolve())
    assert Path(previous_helpers.__file__).resolve().parent == args.shared.resolve()
    # Defense in depth: no simulator can accidentally be started by the runner.
    evaluator.get_libero_env = evaluator.run_single_episode = forbid_environment
    from validate_future_prior_probe import CHECKPOINT_SHA256, STATS_SHA256, PRETRAINED_ASSETS
    checkpoint = args.assets / 'libero_uncond_2cam224.pt'
    stats = args.assets / 'libero_uncond_2cam224_dataset_stats.json'
    assert sha256(checkpoint) == CHECKPOINT_SHA256 and sha256(stats) == STATS_SHA256
    for name, digest in PRETRAINED_ASSETS.items():
        assert sha256(args.assets / name) == digest
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(args.source / 'configs'), version_base=None):
        cfg = compose(config_name='sim_libero', overrides=[
            'task=libero_uncond_2cam224_1e-4', f'ckpt={checkpoint}',
            f'EVALUATION.dataset_stats_path={stats}', f'EVALUATION.output_dir={args.output}',
            'EVALUATION.num_trials=3', 'EVALUATION.replan_steps=10', 'EVALUATION.num_inference_steps=10',
            'EVALUATION.sigma_shift=5.0', 'EVALUATION.compile_action_infer=true',
            'EVALUATION.visualize_future_video=false', 'EVALUATION.use_action_ensembler=false',
            'AUDIT.enabled=false', 'ORACLE_DYNAMIC_N.enabled=false',
            'ADAPTIVE_INTEGRATION.enabled=false', 'FUTURE_PRIOR.enabled=false'])
    assert cfg.seed == 42 and cfg.EVALUATION.replan_steps == 10 and cfg.EVALUATION.binarize_gripper
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_name(0) == 'NVIDIA H100 80GB HBM3', 'Unexpected allocation; do not silently change the hardware contract'
    assert torch.__version__ == '2.7.1+cu128' and torch.version.cuda == '12.8'
    args.output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, args.output / 'config.yaml', resolve=True)
    evaluator.set_global_seed(42, get_worker_init_fn=False)
    start = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda')
    evaluator._load_model_checkpoint(model, str(checkpoint))
    model = model.to('cuda').eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(evaluator.load_dataset_stats_from_json(str(stats)))
    torch.cuda.synchronize()
    runtime = dict(harness_sha256=harness_sha, shared_harness_sha256=shared_sha, source_sha256=source_sha,
        harness_directory=str(harness), source_directory=str(args.source), shared_directory=str(args.shared),
        runner_sha256=sha256(Path(__file__)), model_dtype=str(model.torch_dtype), layer_count=model.mot.num_layers,
        baseline_inputs_sha256=catalog['inputs_sha256'], replay_inputs_sha256=catalog['replay_inputs_sha256'],
        config_sha256=sha256(args.output / 'config.yaml'), checkpoint_sha256=CHECKPOINT_SHA256,
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        model_load_seconds=time.perf_counter()-start, samplers=list(SAMPLERS),
        interpretation='genuine_old_kv_current_explicit_proprio', prompt_template=evaluator.DEFAULT_PROMPT,
        environment_episodes=0, environment_steps=0, future_probes=0, future_rgb_decodes=0,
        previous_action_priors=0, adaptive_choices=0, text_embedding_cache=0,
        timing='Synchronized complete released prediction; additional stage synchronization; validation, archive copies, KV drift, loading and warmup excluded',
        donor_rule=catalog['donor_rule'])
    save(args.output / 'runtime.json', runtime)

    def make_predict(state):
        path = args.shared / state['observation_file']
        assert sha256(path) == state['observation_sha256']
        with np.load(path, allow_pickle=False) as data:
            obs = previous_helpers.replay_observation(data)
            assert np.array_equal(evaluator._extract_sim_state(obs), data['raw_proprio'])
            proprio = evaluator._normalize_proprio(evaluator._extract_sim_state(obs), processor).cpu().numpy()
            assert np.array_equal(proprio, data['normalized_proprio'])
            images = evaluator.get_libero_image(obs)
            assert all(np.array_equal(value, data['image_' + name]) for name, value in images.items())
        def predict():
            return evaluator._predict_action_chunk(obs=obs, task_description=state['instruction'],
                model=model, processor=processor, cfg=cfg, action_horizon=32,
                input_h=int(cfg.data.train.video_size[0]), input_w=int(cfg.data.train.video_size[1]), model_device='cuda')
        return predict, proprio

    adapter = OfflineKVAdapter(model, compiled=True)
    adapter.install()
    try:
        collect(adapter, catalog, make_predict, args.output, runtime)
    finally:
        adapter.restore()


if __name__ == '__main__':
    main()
