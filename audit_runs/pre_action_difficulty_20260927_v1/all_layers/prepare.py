"""Create then freeze an isolated source snapshot; never submits a job."""
import argparse
import shutil
from pathlib import Path
from io_utils import read, save, sha, validate_plan

ROOT = Path(__file__).resolve().parent
AUDITS = ROOT.parents[1]
PARENT = AUDITS / 'one_pass_future_kv_20260924_v1/source_v1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['copy', 'freeze'])
    args = parser.parse_args()
    if args.mode == 'copy':
        source = ROOT / 'source_working'
        source.mkdir(exist_ok=False)
        for row in read(PARENT / 'SOURCE_MANIFEST.json')['files']:
            assert sha(PARENT / row['path']) == row['sha256']
            target = source / row['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PARENT / row['path'], target)
        return
    frozen = ROOT / 'frozen_v1'
    frozen.mkdir(exist_ok=False)
    source = frozen / 'source_v1'
    files, changed = [], []
    for row in read(PARENT / 'SOURCE_MANIFEST.json')['files']:
        assert sha(PARENT / row['path']) == row['sha256']
        target = source / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'source_working' / row['path'], target)
        digest = sha(target)
        files.append(dict(path=row['path'], sha256=digest))
        if digest != row['sha256']:
            changed.append(row['path'])
    assert changed == ['src/fastwam/models/wan22/fastwam.py'], changed
    save(source / 'SOURCE_MANIFEST.json', dict(files=files, changed_files=changed,
        parent=str(PARENT), parent_manifest_sha256=sha(PARENT / 'SOURCE_MANIFEST.json'),
        change='Opt-in current-V-only early return after prefill and before action schedule'))
    copies = {name: ROOT / name for name in ['PROTOCOL.md', 'io_utils.py', 'collect.py',
        'run.sh', 'test_contract.py']}
    copies.update({'feature_defs.py': ROOT.parent / 'feature_defs.py',
        'INPUTS.json': AUDITS / 'prior_guided_compute_20260927_v1/frozen_v1/INPUTS.json',
        'STAGE1_INVENTORY.json': ROOT.parent / 'INVENTORY.json',
        'STAGE1_FEATURES.npz': ROOT.parent / 'FEATURES.npz',
        'collection_config.yaml': Path('/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_v1/collection/manager_config.yaml')})
    records = []
    for name, original in copies.items():
        shutil.copyfile(original, frozen / name)
        records.append(dict(path=str(frozen / name), sha256=sha(frozen / name)))
    records.append(dict(path=str(source / 'SOURCE_MANIFEST.json'), sha256=sha(source / 'SOURCE_MANIFEST.json')))
    plan = dict(schema='preaction-current-v-layers-v1', source=str(source), files=records,
        states=772, layers=list(range(30)), warmup_prefills=3, measured_prefills=772,
        expected_action_nfe=0, output='/data/ckpt/FastWAM/audits/20260927_preaction_layers_v1',
        user_authorization='OK,我知道了,可以提交，授权',
        scope='single GPU / computing-cluster-01e / SPOT NORMAL / zero retries / two-hour cap')
    save(frozen / 'RUN_PLAN.json', plan)
    validate_plan(frozen / 'RUN_PLAN.json')
    save(ROOT / 'FROZEN_RECORD.json', dict(plan_sha256=sha(frozen / 'RUN_PLAN.json'),
        source_manifest_sha256=sha(source / 'SOURCE_MANIFEST.json'), source_files=len(files)))
    print('PREFILL_ONLY_FROZEN', frozen, flush=True)


if __name__ == '__main__':
    main()
