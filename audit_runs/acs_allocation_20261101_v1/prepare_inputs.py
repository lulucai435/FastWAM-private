"""CPU-only input preparation: 24 predeclared new episodes plus two old gates.

No model is loaded. Selection uses task/episode IDs and fractional frame position,
not actions, model errors, or success. The root experiment owns final sealing.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BASE = REPO / 'audit_runs/action_residual_acs_20261019_v1'
DATA = REPO / 'data/robotwin_h64_assets/extracted_dataset/robotwin2.0'
DEPS = REPO / 'data/robotwin_h64_assets'
SOURCE = BASE / 'source'
EPISODES = ()
OFFSETS = (37, 137)
PHASE_FRACTIONS = ((1, 3), (2, 3))
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')

sys.path[:0] = [str(SOURCE/'src'), str(DEPS/'runtime_numpy126_v1'),
                str(DEPS/'runtime_extra_deps_v1'), str(DEPS/'runtime_deps_v1/rmbench_eval_deps')]
sys.modules.setdefault('prepare_inputs', sys.modules[__name__])
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('DIFFSYNTH_SKIP_DOWNLOAD', 'true')
os.environ.setdefault('HF_HOME', tempfile.mkdtemp(prefix='allocation-inputs-hf-', dir='/tmp'))
os.environ.setdefault('HF_DATASETS_CACHE', str(Path(os.environ['HF_HOME'])/'datasets'))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def episode_ids(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get('episode_index'), int):
            yield obj['episode_index']
        for value in obj.values():
            yield from episode_ids(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from episode_ids(value)


def child_environment():
    """Heavy imports and all dataset objects live only in short-lived children."""
    os.environ['ACCELERATE_USE_CPU'] = 'true'
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
    from fastwam.datasets.lerobot.lerobot.lerobot_dataset import MultiLeRobotDataset
    from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset, DEFAULT_PROMPT
    from fastwam.utils import misc
    torch.set_num_threads(2)
    class SelectedMultiLeRobotDataset(MultiLeRobotDataset):
        def __init__(self, *args, episodes=None, **kwargs):
            assert episodes is not None and len(episodes) == 1
            super().__init__(*args, episodes={name: list(EPISODES) for name in episodes}, **kwargs)
    class SelectedBaseLerobotDataset(BaseLerobotDataset):
        multi_dataset_cls = SelectedMultiLeRobotDataset
    class SelectedRobotVideoDataset(RobotVideoDataset):
        base_dataset_cls = SelectedBaseLerobotDataset
    globals()['SelectedRobotVideoDataset'] = SelectedRobotVideoDataset
    out = ROOT/'inputs'
    misc.register_work_dir(out)
    with initialize_config_dir(config_dir=str(SOURCE/'configs'), version_base='1.3'):
        cfg = compose(config_name='sim_robotwin', overrides=['task=robotwin_uncond_3cam_384_release_1e-4'])
    dc = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))
    dc._target_ = 'prepare_inputs.SelectedRobotVideoDataset'
    dc.dataset_dirs = [str(DATA)]
    dc.pretrained_norm_stats = json.loads((BASE/'BASE_EXECUTION_MANIFEST.json').read_text())['assets']['robotwin']['stats']
    dc.val_set_proportion = 0.
    dc.is_training_set = False
    initial = ROOT/'preparation_history/DATA_CONFIG_initial.yaml'
    assert OmegaConf.to_container(dc, resolve=True) == OmegaConf.to_container(OmegaConf.load(initial), resolve=True), 'Decoder config changed'
    runtime = dict(python=sys.version, numpy=np.__version__, torch=torch.__version__, device='cpu', model_loaded=False)
    return np, torch, instantiate, dc, DEFAULT_PROMPT, runtime


def child(mode, identifier=None):
    global EPISODES
    np, torch, instantiate, dc, prompt_template, runtime = child_environment()
    import pyarrow.parquet as pq
    rows = json.loads((ROOT/'COHORT.json').read_text())['rows']
    out = ROOT/'inputs'
    receipt_dir = out/'cpu_receipts'
    receipt_dir.mkdir(exist_ok=True)
    tasks = {r['task_index']: r['task'] for r in map(json.loads, (DATA/'meta/tasks.jsonl').read_text().splitlines())}
    def expected_prompt(row, frame=None):
        eid = row['episode_index']
        indices = pq.read_table(DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet', columns=['task_index']).to_pydict()['task_index']
        text = tasks[indices[row['frame_index'] if frame is None else frame]]
        if '@' in text:
            text = text.split('@')[1]
        return prompt_template.format(task=text)
    def validate_npz(row, path, validate_prompt=True):
        with np.load(path, allow_pickle=False) as data:
            assert data['input_image'].shape == (1, 3, 384, 320)
            assert data['proprio'].shape == (1, 14)
            assert data['initial_noise'].shape == (1, 32, 14)
            for name in ('input_image', 'proprio', 'initial_noise'):
                assert np.isfinite(data[name]).all()
            assert data['input_image'].min() >= -1.000001 and data['input_image'].max() <= 1.000001
            noise = torch.randn((1, 32, 14), generator=torch.Generator().manual_seed(row['initial_noise_seed'])).numpy()
            assert np.array_equal(noise, data['initial_noise'])
            if validate_prompt:
                assert str(data['prompt'].item()) == expected_prompt(row)
    def save_receipt(row, **extra):
        write_json(receipt_dir/f"state_{row['id']:05d}.json", dict(row=row, runtime=runtime,
            decoder_config_sha256=sha(out/'DATA_CONFIG.yaml'), preparation_script_sha256=sha(__file__), **extra))
    if mode == 'validate-existing':
        for row in rows:
            path = out/f"state_{row['id']:05d}.npz"
            if row['evaluation_role'] != 'screen' or not path.exists():
                continue
            validate_npz(row, path)
            row.update(file=str(path), observation_sha256=sha(path))
            save_receipt(row, reused_prior_cpu_output=True,
                         validation='Shape, finiteness, pixel range, exact seeded noise, actual frame instruction, identical frozen config; no re-decoding of these images.',
                         original_generator_sha256=sha(ROOT/'preparation_history/prepare_inputs_before_process_isolation.py'))
        return
    row = next(r for r in rows if r['id'] == int(identifier))
    EPISODES = (row['episode_index'],)
    dataset = instantiate(dc, use_text_embed_cache=False)
    start = int(dataset.lerobot_dataset.episode_data_index['from'][0])
    sample = dataset._get(start+row['frame_index'])
    assert sample['prompt'] == expected_prompt(row)
    if row['evaluation_role'] == 'reproduction_gate':
        validate_npz(row, row['file'], validate_prompt=False)
        with np.load(row['file'], allow_pickle=False) as old:
            di = float(np.max(np.abs(sample['video'][:, 0].numpy()-old['input_image'][0])))
            dp = float(np.max(np.abs(sample['proprio'][0].numpy()-old['proprio'][0])))
            historical = sample
            if row['prompt_source_frame_index'] != row['frame_index']:
                historical = dataset._get(start+row['prompt_source_frame_index'])
            archived_prompt = str(old['prompt'].item())
            assert historical['prompt'] == expected_prompt(row, row['prompt_source_frame_index']) == archived_prompt
            assert di <= 1e-6 and dp <= 1e-6
            gate = dict(id=row['id'], archive_id=row['archive_id'], split=row['split'],
                        image_max_abs=di, proprio_max_abs=dp, initial_noise_max_abs=0.,
                        current_frame_prompt_equal=sample['prompt'] == archived_prompt,
                        historical_prompt_equal=True, prompt_source_frame_index=row['prompt_source_frame_index'],
                        decoded_current_prompt=sample['prompt'], archived_prompt=archived_prompt,
                        image_shape=list(old['input_image'].shape), proprio_shape=list(old['proprio'].shape),
                        initial_noise_shape=list(old['initial_noise'].shape))
        save_receipt(row, gate=gate)
        return
    path = out/f"state_{row['id']:05d}.npz"
    assert not path.exists(), 'Existing output must use the explicit reuse validation path'
    image = sample['video'][:, 0].numpy().astype(np.float32)[None]
    proprio = sample['proprio'][0].numpy().astype(np.float32)[None]
    noise = torch.randn((1, 32, 14), generator=torch.Generator().manual_seed(row['initial_noise_seed'])).numpy()
    np.savez_compressed(path, input_image=image, proprio=proprio, initial_noise=noise, prompt=np.asarray(sample['prompt']))
    validate_npz(row, path)
    row.update(file=str(path), observation_sha256=sha(path))
    save_receipt(row, reused_prior_cpu_output=False)


def main():
    global EPISODES
    assert not (ROOT/'MANIFEST.json').exists(), 'Root experiment already sealed'
    assert not (ROOT/'INPUT_SOURCE_PINS.json').exists(), 'Inputs already prepared'
    out = ROOT/'inputs'
    out.mkdir(exist_ok=True)
    pins = {}
    print('INPUT_PREP_STAGE', 'history_and_source_hashes', flush=True)

    def pin(path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        if expected is not None:
            assert digest == expected, f'Source hash mismatch: {path}'
        pins[str(path)] = digest

    history_paths = subprocess.check_output([
        'rg', '--files', str(REPO/'audit_runs'), '-g', 'INPUTS.json', '-g', 'COHORT.json',
        '-g', 'inputs.json', '-g', 'REUSED_INPUTS.json', '-g', '!**/source/**',
        '-g', '!**/.venv/**', '-g', '!**/node_modules/**', '-g', '!**/.git/**'], text=True).splitlines()
    history = []
    used = set()
    for name in sorted(history_paths):
        path = Path(name).resolve()
        if ROOT in path.parents:
            continue
        pin(path)
        ids = set(episode_ids(json.loads(path.read_text())))
        used.update(ids)
        history.append(dict(path=str(path), episode_indices=sorted(ids)))

    seed_inputs = BASE/'INPUTS.json'
    pin(seed_inputs)
    seed_rows = json.loads(seed_inputs.read_text())['states']
    blocks = sorted({(r['task_index'], r['task_block']) for r in seed_rows})
    assert len(blocks) == 12
    for path in sorted((DATA/'meta').glob('*.json*')):
        pin(path)
    metadata = {e['episode_index']: e for e in
                map(json.loads, (DATA/'meta/episodes.jsonl').read_text().splitlines())}
    episodes = []
    rows = []
    for task, block in blocks:
        for offset, (numerator, denominator) in zip(OFFSETS, PHASE_FRACTIONS):
            eid = block*500+offset
            assert eid not in used, f'Predeclared episode appears in historical inputs: {eid}'
            length = metadata[eid]['length']
            # Nearest stride-8 point to the fractional position; lower index on ties.
            frame = min(range(0, length, 8),
                        key=lambda f: (abs(denominator*f-numerator*(length-1)), f))
            parquet = DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet'
            videos = [DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{camera}/episode_{eid:06d}.mp4'
                      for camera in CAMERAS]
            for path in [parquet, *videos]:
                pin(path)
            row = dict(id=len(rows), split='screen', evaluation_role='screen', task_index=task,
                       task_block=block, episode_index=eid, frame_index=frame, episode_length=length,
                       sequence_index=0, phase_fraction=[numerator, denominator],
                       observed_frame_fraction=frame/(length-1), initial_noise_seed=20261101+eid*1000+frame)
            rows.append(row)
            episodes.append(dict(task_index=task, task_block=block, episode_index=eid,
                                 episode_length=length, split='screen', frames=[frame],
                                 parquet_path=str(parquet), video_paths=list(map(str, videos))))

    cliff = REPO/'audit_runs/cache_cliff_20261029_v1/COHORT.json'
    pin(cliff)
    old_rows = json.loads(cliff.read_text())['rows']
    gates = []
    old_decoder_cohort = REPO/'audit_runs/dynamic_cache_budget_20261025_v1/COHORT.json'
    pin(old_decoder_cohort)
    pin(REPO/'audit_runs/dynamic_cache_budget_20261025_v1/dataset.py')
    old_decoder_episodes = json.loads(old_decoder_cohort.read_text())['episodes']
    for split in ('validation', 'test'):
        old = min((r for r in old_rows if r['split'] == split), key=lambda r: r['id'])
        row = dict(old, id=len(rows), archive_id=old['id'], evaluation_role='reproduction_gate',
                   arm_names=['full', 'global50', 'global60'])
        if split == 'validation':
            # The old development decoder froze the instruction at the episode's
            # early anchor, even for its frame-zero image/proprio observations.
            anchor = next(e for e in old_decoder_episodes if e['episode_index'] == row['episode_index'])
            row['prompt_source_frame_index'] = anchor['frame_index']
            row['prompt_source_file'] = anchor['file']
            pin(anchor['file'])
        else:
            row['prompt_source_frame_index'] = row['frame_index']
        eid = row['episode_index']
        pin(DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet')
        for camera in CAMERAS:
            pin(DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{camera}/episode_{eid:06d}.mp4')
        pin(row['file'], row['observation_sha256'])
        archive = Path(row['archive_dir'])
        receipt_path = archive/'COMPLETE.json'
        pin(receipt_path)
        receipt = json.loads(receipt_path.read_text())
        for name, digest in receipt['files'].items():
            pin(archive/name, digest)
        rows.append(row)
        gates.append(row)

    policy = dict(task_blocks=[b for _, b in blocks], episode_offsets=list(OFFSETS),
                  selection='IDs only; offset37 at1/3 and offset137 at2/3; nearest stride8 frame, lower tie-break',
                  consulted_outcomes=False, screened_new_states=24, old_reproduction_gates=2,
                  new_prompt_policy='Use the actual selected-frame instruction; freeze it in the input npz.',
                  old_prompt_policy='Preserve archived npz exactly; validation uses historical episode-anchor instruction.',
                  scope='No episode reuse in checked historical input/cohort manifests. Seen tasks and recorded demonstrations; no claim of model-training novelty or unseen-task generalization.',
                  history_manifest_count=len(history), history_episode_count=len(used))
    cohort = dict(selection_policy=policy, episodes=episodes, rows=rows, historical_manifest_audit=history)
    write_json(ROOT/'COHORT.json', cohort)

    execution = BASE/'BASE_EXECUTION_MANIFEST.json'
    pin(execution)
    stats = json.loads(execution.read_text())['assets']['robotwin']['stats']
    pin(stats, json.loads(execution.read_text())['assets']['robotwin']['stats_sha'])
    source_manifest = BASE/'source_manifest.json'
    pin(source_manifest)
    for name, digest in json.loads(source_manifest.read_text())['files'].items():
        pin(BASE/name, digest)
    pin(REPO/'audit_runs/global_dynamic_cache_20261025_v1/decode_data.py')
    pin(__file__)

    assert len({r['episode_index'] for r in rows}) == 26
    log_dir = out/'cpu_logs'
    log_dir.mkdir(exist_ok=True)
    def run_child(mode, identifier=None):
        label = mode if identifier is None else f'{mode}_{identifier:05d}'
        argv = [sys.executable, str(Path(__file__).resolve()), '--child', mode]
        if identifier is not None:
            argv.append(str(identifier))
        with (log_dir/f'{label}.log').open('w') as log:
            completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=300)
        if completed.returncode != 0:
            print((log_dir/f'{label}.log').read_text()[-6000:], flush=True)
            raise RuntimeError(f'CPU child failed: {label}, returncode={completed.returncode}')
        print('CPU_CHILD_COMPLETE', label, flush=True)
    run_child('validate-existing')
    # Old gates run first; then each remaining episode gets its own process.
    ordered = sorted(rows, key=lambda r: (r['evaluation_role'] != 'reproduction_gate', r['id']))
    for row in ordered:
        receipt_path = out/'cpu_receipts'/f"state_{row['id']:05d}.json"
        if not receipt_path.exists():
            run_child('decode', row['id'])
        receipt = json.loads(receipt_path.read_text())
        assert all(receipt['row'][key] == value for key, value in row.items()), row['id']
        row.update(receipt['row'])
        pin(row['file'], row['observation_sha256'])
        pin(receipt_path)
    decode_gates = [json.loads((out/'cpu_receipts'/f"state_{r['id']:05d}.json").read_text())['gate'] for r in gates]
    runtime = json.loads((out/'cpu_receipts/state_00000.json').read_text())['runtime']

    write_json(out/'INPUTS.json', rows)
    write_json(out/'DECODE_GATES.json', decode_gates)
    if (out/'DECODE_GATE_FAILURE.json').exists():
        initial = json.loads((out/'DECODE_GATE_FAILURE.json').read_text())
        initial['resolved_by'] = 'Verified historical decoder froze validation prompt at episode240/frame13; image/proprio/frame0 are exact. No archived input was changed.'
        write_json(ROOT/'preparation_history/INITIAL_DECODE_GATE_DIAGNOSTIC.json', initial)
        (out/'DECODE_GATE_FAILURE.json').unlink()
    cohort['rows'] = rows
    write_json(ROOT/'COHORT.json', cohort)
    for path in [out/'INPUTS.json', out/'DECODE_GATES.json', out/'DATA_CONFIG.yaml', out/'dataset_stats.json', ROOT/'COHORT.json']:
        pin(path)
    for path in sorted((ROOT/'preparation_history').iterdir()):
        if path.is_file():
            pin(path)
    write_json(ROOT/'INPUT_SOURCE_PINS.json', dict(source_pins=pins, selection_policy=policy,
               decoder_runtime=runtime, decode_gates=decode_gates,
               process_isolation='stdlib-only parent; one episode per decoding child; prior12 outputs explicitly validated before reuse'))
    print('INPUTS_COMPLETE', dict(screen=24, reproduction_gate=2, source_pins=len(pins)), flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        child(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        main()
