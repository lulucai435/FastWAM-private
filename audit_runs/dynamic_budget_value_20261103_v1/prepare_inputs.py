"""170-input dynamic-budget cohort with verified task identities.

The coordinator uses only the standard library. Training/validation inputs are
referenced unchanged; each new test episode is decoded in a separate CPU child.
"""
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BASE = REPO/'audit_runs/action_residual_acs_20261019_v1'
PREVIOUS = REPO/'audit_runs/acs_allocation_20261101_v1'
DATA = REPO/'data/robotwin_h64_assets/extracted_dataset/robotwin2.0'
SOURCE = BASE/'source'
HELPER = PREVIOUS/'prepare_inputs.py'
DEV_QUANTILES = ((1,4), (1,2), (3,4))
TEST_QUANTILES = ((1,4), (3,4))
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def load_child_environment(episodes):
    # The previous sealed helper already implements the frozen data config and
    # single-episode dataset restriction. Its source file is never modified.
    os.environ['ACCELERATE_USE_CPU'] = 'true'
    spec = importlib.util.spec_from_file_location('_sealed_cpu_input_helper', HELPER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    module.EPISODES = tuple(episodes)
    sys.modules['prepare_inputs'] = module
    return module.child_environment()


def child(mode, episode=None):
    rows = read(ROOT/'COHORT.json')['rows']
    if mode == 'reuse':
        selected = [r for r in rows if r['input_origin'] != 'new_decode']
        episodes = ()
    else:
        selected = [r for r in rows if r['input_origin'] == 'new_decode' and r['episode_index'] == int(episode)]
        assert len(selected) == 2
        episodes = (int(episode),)
    np, torch, instantiate, dc, prompt_template, runtime = load_child_environment(episodes)
    receipts = ROOT/'inputs/cpu_receipts'
    receipts.mkdir(exist_ok=True)
    def validate(row, path):
        assert sha(path) == row['observation_sha256']
        with np.load(path, allow_pickle=False) as raw:
            assert raw['input_image'].shape == (1,3,384,320)
            assert raw['proprio'].shape == (1,14)
            assert raw['initial_noise'].shape == (1,32,14)
            assert all(np.isfinite(raw[k]).all() for k in ('input_image','proprio','initial_noise'))
            assert raw['input_image'].min() >= -1.000001 and raw['input_image'].max() <= 1.000001
            assert str(raw['prompt'].item()).strip()
            noise = torch.randn((1,32,14), generator=torch.Generator().manual_seed(row['initial_noise_seed'])).numpy()
            assert np.array_equal(noise, raw['initial_noise'])
    def receipt(row, **extra):
        dump(receipts/f"state_{row['id']:05d}.json", dict(row=row, runtime=runtime,
             preparation_script_sha256=sha(__file__), frozen_helper_sha256=sha(HELPER),
             decoder_config_sha256=sha(ROOT/'inputs/DATA_CONFIG.yaml'), **extra))
    if mode == 'reuse':
        for row in selected:
            validate(row, row['file'])
            receipt(row, validation='Original NPZ hash, shape, finiteness, pixel range, exact seeded noise and nonempty preserved prompt. Image/proprio are not decoded again; old prompt policy is preserved.', image_redecoded=False)
        print('REUSE_INPUTS_VALIDATED', len(selected), flush=True)
        return
    import pyarrow.parquet as pq
    eid = int(episode)
    indices = pq.read_table(DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet', columns=['task_index']).to_pydict()['task_index']
    wanted = {indices[r['frame_index']] for r in selected}
    task_texts = {}
    with (DATA/'meta/tasks.jsonl').open() as stream:
        for line in stream:
            item = json.loads(line)
            if item['task_index'] in wanted:
                task_texts[item['task_index']] = item['task']
                if len(task_texts) == len(wanted):
                    break
    assert set(task_texts) == wanted
    dataset = instantiate(dc, use_text_embed_cache=False)
    start = int(dataset.lerobot_dataset.episode_data_index['from'][0])
    for row in selected:
        sample = dataset._get(start+row['frame_index'])
        text = task_texts[indices[row['frame_index']]]
        if '@' in text:
            text = text.split('@')[1]
        assert sample['prompt'] == prompt_template.format(task=text)
        path = ROOT/'inputs'/f"state_{row['id']:05d}.npz"
        temp = path.with_suffix('.pending.npz')
        image = sample['video'][:,0].numpy().astype(np.float32)[None]
        proprio = sample['proprio'][0].numpy().astype(np.float32)[None]
        noise = torch.randn((1,32,14), generator=torch.Generator().manual_seed(row['initial_noise_seed'])).numpy()
        np.savez_compressed(temp, input_image=image, proprio=proprio, initial_noise=noise,
                            prompt=np.asarray(sample['prompt']))
        temp.replace(path)
        row.update(file=str(path), observation_sha256=sha(path))
        validate(row, path)
        receipt(row, image_redecoded=True, prompt_verified_against_selected_parquet_frame=True)
        print('NEW_INPUT_DECODED', row['id'], eid, row['frame_index'], flush=True)
        del sample, image, proprio, noise
        gc.collect()


def main():
    import audit_task_identity as identity
    assert not (ROOT/'MANIFEST.json').exists(), 'Experiment already sealed'
    assert not (ROOT/'INPUT_SOURCE_PINS.json').exists(), 'Inputs already prepared'
    out = ROOT/'inputs'
    out.mkdir(exist_ok=True)
    pins = {}
    def pin(path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        if expected is not None:
            assert digest == expected, path
        assert str(path) not in pins or pins[str(path)] == digest, path
        pins[str(path)] = digest
    audit_path = ROOT/'TASK_IDENTITY_AUDIT.json'
    audit = read(audit_path)
    assert not audit['identities_requiring_review']
    assert audit['proposed_counts'] == dict(train=96, validation=48, test=24, total=168, new_decodes=24)
    for path, digest in audit['source_pins'].items():
        pin(path, digest)
    pin(audit_path)
    pin(__file__)
    pin(HELPER)
    pin(PREVIOUS/'MANIFEST.json')
    pool = {}
    for path in identity.POOLS:
        pin(path)
        for row in read(path):
            pool.setdefault((row['episode_index'],row['frame_index']), dict(row, source_inputs=str(path)))
    by_episode = {}
    for row in pool.values():
        by_episode.setdefault(row['episode_index'], []).append(row)
    for group in by_episode.values():
        group.sort(key=lambda r:r['frame_index'])
    episodes = []
    rows = []
    for split in ('train','validation'):
        for task in audit['proposed_development_tasks']:
            eids = task['train_episodes'] if split == 'train' else [task['validation_episode']]
            for eid in eids:
                candidates = by_episode[eid]
                info = audit['episode_identities'][str(eid)]
                assert info['task_index'] == task['task_index']
                chosen = []
                for numerator, denominator in DEV_QUANTILES:
                    old = min(candidates, key=lambda r:(abs(denominator*r['frame_index']-numerator*(info['episode_length']-1)),r['frame_index']))
                    row = dict(old, id=len(rows), split=split, evaluation_role='screen',
                               input_origin='reused_development', source_input_id=old['id'],
                               source_split=old['split'], legacy_task_index=old['task_index'],
                               task_index=task['task_index'], task_name=task['task_name'],
                               phase_fraction=[numerator,denominator], episode_length=info['episode_length'],
                               prompt_policy='Preserve original NPZ prompt and noise unchanged',
                               previously_used_in_acceleration_development=True)
                    if 'task_block' in row:
                        row['legacy_task_block'] = row.pop('task_block')
                    pin(row['file'],row['observation_sha256'])
                    rows.append(row)
                    chosen.append(row['frame_index'])
                assert len(set(chosen)) == 3
                episodes.append(dict(episode_index=eid,task_index=task['task_index'],task_name=task['task_name'],
                                     split=split,frames=chosen,input_origin='reused_development'))
    assert len(rows) == 144
    for task in audit['proposed_test_tasks']:
        assert not task['historically_exposed']
        for ep in task['episodes']:
            eid, length = ep['episode_index'], ep['length']
            info = audit['episode_identities'][str(eid)]
            assert info['task_index'] == task['task_index'] and ep['assets_present']
            parquet = DATA/f'data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet'
            videos = [DATA/f'videos/chunk-{eid//1000:03d}/observation.images.{c}/episode_{eid:06d}.mp4' for c in CAMERAS]
            for path in [parquet,*videos]:
                pin(path)
            frames = []
            for numerator, denominator in TEST_QUANTILES:
                frame = min(range(0,length,8),key=lambda f:(abs(denominator*f-numerator*(length-1)),f))
                rows.append(dict(id=len(rows),split='test',evaluation_role='screen',input_origin='new_decode',
                    task_index=task['task_index'],task_name=task['task_name'],episode_index=eid,
                    episode_length=length,frame_index=frame,phase_fraction=[numerator,denominator],
                    initial_noise_seed=20261103+eid*1000+frame,
                    prompt_policy='Actual selected-frame instruction, verified against parquet task_index',
                    previously_used_in_acceleration_development=False))
                frames.append(frame)
            assert len(set(frames)) == 2
            episodes.append(dict(episode_index=eid,task_index=task['task_index'],task_name=task['task_name'],
                                 split='test',frames=frames,input_origin='new_decode',
                                 parquet_path=str(parquet),video_paths=list(map(str,videos))))
    prior_cohort = read(PREVIOUS/'COHORT.json')
    pin(PREVIOUS/'COHORT.json')
    pin(PREVIOUS/'inputs/DECODE_GATES.json')
    for old in [r for r in prior_cohort['rows'] if r['evaluation_role'] == 'reproduction_gate']:
        row = dict(old,id=len(rows),split='gate',archive_split=old['split'],legacy_split=old['split'],
                   input_origin='historical_reproduction_gate',source_inputs=str(PREVIOUS/'COHORT.json'),
                   source_input_id=old['id'],legacy_task_index=old['task_index'],archive_task_index=old['task_index'],
                   task_index=0,task_name='adjust_bottle',archive_format='budget_indicators',
                   arm_names=['full','global50','global60'])
        pin(row['file'],row['observation_sha256'])
        folder = Path(row['archive_dir'])
        pin(folder/'COMPLETE.json')
        for name,digest in read(folder/'COMPLETE.json')['files'].items():
            pin(folder/name,digest)
        rows.append(row)
    assert len(rows) == 170
    dev_tasks = {r['task_index'] for r in rows if r['split'] in ('train','validation')}
    test_tasks = {r['task_index'] for r in rows if r['split']=='test'}
    assert len(dev_tasks)==16 and len(test_tasks)==6 and not dev_tasks&test_tasks
    assert not test_tasks & set(audit['historical_true_task_ids'])
    train_eids = {r['episode_index'] for r in rows if r['split']=='train'}
    val_eids = {r['episode_index'] for r in rows if r['split']=='validation'}
    assert len(train_eids)==32 and len(val_eids)==16 and not train_eids&val_eids
    policy = dict(counts=dict(train=96,validation=48,test=24,gate=2,total=170),
        development_tasks=sorted(dev_tasks),test_tasks=sorted(test_tasks),
        development_selection='All16 historically exposed true tasks with at least3 eligible existing episodes; lowest2 episode IDs train, third validation; no model outputs used.',
        development_phases=list(DEV_QUANTILES),test_phases=list(TEST_QUANTILES),
        frame_selection='Nearest existing frame for reuse, nearest stride8 for new decode; exact rational distance, earlier frame on ties.',
        test_selection='Lowest6 true task IDs absent from checked historical acceleration-development inputs; verified task templates, not legacy500 groups.',
        identity_audit=str(audit_path),test_scope='Held out from checked acceleration-method development/calibration; not a claim of pretrained-policy training novelty.',
        reused_scope='All144 development inputs were previously explored, including rows previously labeled test; they are explicitly development data now.',
        inference_scope='CPU input preparation only; no model inference, action-error or SR-based selection.')
    cohort = dict(selection_policy=policy,episodes=episodes,rows=rows)
    dump(ROOT/'COHORT.json',cohort)
    for path in sorted((DATA/'meta').glob('*.json*')):
        pin(path)
    pin(BASE/'source_manifest.json')
    for name,digest in read(BASE/'source_manifest.json')['files'].items():
        pin(BASE/name,digest)
    execution = BASE/'BASE_EXECUTION_MANIFEST.json'
    pin(execution)
    assets = read(execution)['assets']['robotwin']
    pin(assets['stats'],assets['stats_sha'])
    initial = ROOT/'preparation_history/DATA_CONFIG_initial.yaml'
    initial.parent.mkdir(exist_ok=True)
    shutil.copyfile(PREVIOUS/'inputs/DATA_CONFIG.yaml',initial)
    shutil.copyfile(initial,out/'DATA_CONFIG.yaml')
    pin(initial)
    logs = out/'cpu_logs'
    logs.mkdir(exist_ok=True)
    def run_child(mode,identifier=None):
        label = mode if identifier is None else f'{mode}_{identifier:06d}'
        argv = [sys.executable,str(Path(__file__).resolve()),'--child',mode]
        if identifier is not None:
            argv.append(str(identifier))
        with (logs/f'{label}.log').open('w') as stream:
            result = subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,timeout=360)
        if result.returncode:
            print((logs/f'{label}.log').read_text()[-6000:],flush=True)
            raise RuntimeError((label,result.returncode))
        print('CPU_CHILD_COMPLETE',label,flush=True)
    print('COHORT_FROZEN_FOR_PREPARATION',policy['counts'],flush=True)
    run_child('reuse')
    for ep in [e for e in episodes if e['input_origin']=='new_decode']:
        run_child('episode',ep['episode_index'])
    for row in rows:
        receipt_path = out/'cpu_receipts'/f"state_{row['id']:05d}.json"
        saved = read(receipt_path)
        assert all(saved['row'][k]==v for k,v in row.items()),row['id']
        row.update(saved['row'])
        pin(row['file'],row['observation_sha256'])
        pin(receipt_path)
    dump(out/'INPUTS.json',rows)
    cohort['rows']=rows
    dump(ROOT/'COHORT.json',cohort)
    for path in [out/'INPUTS.json',out/'DATA_CONFIG.yaml',out/'dataset_stats.json',ROOT/'COHORT.json']:
        pin(path)
    dump(ROOT/'INPUT_SOURCE_PINS.json',dict(source_pins=pins,selection_policy=policy,
         process_isolation='Standard-library coordinator; one episode with two frames per CPU decoding child; no model loaded.',
         reused_inputs=146,new_decoded_inputs=24,
         old_gate_decode_evidence=str(PREVIOUS/'inputs/DECODE_GATES.json')))
    print('INPUTS_COMPLETE',dict(rows=170,reused=146,decoded=24,pins=len(pins)),flush=True)


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':
        child(sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None)
    else:
        main()
