"""Freeze initial-state labels and reuse exact saved inputs when available."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parent
PRIOR = AUDITS / 'first_plan_full120_20261120_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Sealed experiment must not be prepared again'
    for name in ('jobs', 'inputs', 'features', 'results', 'cache', 'robotwin_root/script'):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    for name in ('assets', 'description', 'envs', 'policy', 'task_config'):
        dest = ROOT / 'robotwin_root' / name
        source = (PRIOR / 'robotwin_root' / name).resolve(strict=True)
        if not dest.exists():
            dest.symlink_to(source, target_is_directory=True)
        else:
            assert dest.resolve() == source
    for name in ('eval_policy.py', 'test_render.py'):
        shutil.copy2(PRIOR / 'robotwin_root/script' / name, ROOT / 'robotwin_root/script' / name)
    shutil.copy2(PRIOR / 'scene_state.py', ROOT / 'scene_state.py')
    # This environment already fixes host libcuda, graphics, cuDNN and libffi.
    env = (PRIOR / 'runtime_env.sh').read_text().replace(str(PRIOR), str(ROOT))
    added = ':'.join(str(AUDITS / name) for name in (
        'action_quality_gate_20261115_v1', 'rescue_signal_video_qkv_20261114_v1',
        'rescue_signal_video_action_20261114_v1'))
    env = env.replace('export PYTHONPATH="$STAGE_ROOT:', f'export PYTHONPATH="$STAGE_ROOT:{added}:')
    (ROOT / 'runtime_env.sh').write_text(env)
    labels_path = AUDITS / 'first_plan_classifier_20261120_v1/LABELS.json'
    labels = read(labels_path)
    source_specs = {s['task']+':'+s['pair_sha256']: s for s in read(PRIOR / 'CASES.json')['all_scenes']}
    extra = read(AUDITS / 'first_plan_rescue_supplement_20261120_v1/CASES.json')
    for specs in extra['tasks'].values():
        for spec in specs:
            source_specs[spec['task']+':'+spec['pair_sha256']] = spec
    existing_inputs = {}
    for name in ('low97_rescue_20261112_v2', 'rescue_signal_guards_20261112_v1',
                 'first_plan_rescue_supplement_20261120_v1', 'first_plan_full120_20261120_v1'):
        for path in (AUDITS / name).glob('runs/*/search/episodes/*.json'):
            row = read(path)
            if not row.get('plans'):
                continue
            first = row['plans'][0]
            if 'inputs_path' not in first:
                continue
            assert first['planning_index'] == 0
            assert sha(first['inputs_path']) == first['inputs_sha256']
            existing_inputs.setdefault(row['task']+':'+row['pair_sha256'], dict(
                path=first['inputs_path'], sha256=first['inputs_sha256'],
                dtypes=first['input_dtypes'], input_sha256=first['input_sha256']))
    rows = []
    for record in labels['rows'] + labels['additional_rescued_scenes']:
        key = record['scene_key']
        spec = source_specs[key]
        task, pair_hash = key.split(':')
        state_id = task + '_' + pair_hash[:16]
        current = existing_inputs.get(key, dict(path=str(ROOT / 'inputs' / (state_id+'.npz')),
            sha256=None, dtypes=dict(input_image='torch.bfloat16', proprio='torch.float32')))
        pair = read(spec['pair_path'])
        rows.append(dict(state_id=state_id, scene_key=key, task=task,
            scene_id=spec['source_canonical_scene_id'], source_canonical_scene_id=spec['source_canonical_scene_id'],
            scene_seed=spec['scene_seed'], pair_path=spec['pair_path'], pair_sha256=pair_hash,
            source_pair_manifest_sha256=pair['manifest_sha256'],
            perturbation=spec.get('perturbation'), current=current, reuse_input=key in existing_inputs,
            label=record['primary_binary_label'],
            label_category=record.get('category', 'first_upgrade_rescues'),
            cohort='original120' if key in {r['scene_key'] for r in labels['rows']} else 'additional3',
            source97=record['source97'], upgrade_source=record.get('upgrade_source'),
            first_upgrade_success=record['first_upgrade_success'],
            low97_success=record['low97_success']))
    assert len(rows) == 123 and len({r['scene_key'] for r in rows}) == 123
    write(ROOT / 'CASES.json', dict(rows=rows, source_labels_path=str(labels_path),
        source_labels_sha256=sha(labels_path), total_scenes=123,
        positives=sum(r['label'] == 1 for r in rows), negatives=sum(r['label'] == 0 for r in rows),
        pending_or_neither=sum(r['label'] is None for r in rows),
        exact_existing_inputs=sum(r['reuse_input'] for r in rows)))
    write(ROOT / 'PROTOCOL.json', dict(experiment=ROOT.name,
        purpose='Learn whether only the first inference should use165 instead of97',
        input_collection='Restore only canonical initial states; execute no policy action or full rollout',
        feature='Native current-observation video V pooled at layers9/19/29 over head/left/right cameras; proprio',
        action_blocks_for_features=0, future_observations_used=False, complete_high_action_used=False,
        models=['task_only','proprio_only','world_only','world_proprio'],
        learning=dict(kind='class-balanced L2 logistic', penalty=1., threshold=.5,
            pca_components=8, preprocessing='fit within each training fold', unit='whole canonical scene'),
        execution_order=['initial_inputs','world_prefill','CPU_classifier','resume_remaining5_failed_rollouts'],
        success_guards_cancelled=102,
        limitations=['Development sample selected/exposed in previous experiments',
                    'Only9 known first-upgrade rescues at this snapshot',
                    'Classification recall and false upgrades are not measured policy SR']))
    print('PREPARED', len(rows), 'states', 'positive',sum(r['label']==1 for r in rows),
          'negative',sum(r['label']==0 for r in rows),'exact_inputs',sum(r['reuse_input'] for r in rows))


if __name__ == '__main__':
    main()
