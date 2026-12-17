"""Freeze the now-authorized shift5 attempt. Does not submit or use a GPU."""
from pathlib import Path
import shutil

from artifacts import read, save, sha
from collect_compute import validate_plan

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'one_pass_future_kv_20260924_v1/source_v1'


def main():
    destination = ROOT / 'frozen_v1'
    destination.mkdir(exist_ok=False)
    source = destination / 'source_v1'
    source.mkdir()
    parent_manifest = read(PARENT / 'SOURCE_MANIFEST.json')
    files = []
    changed = []
    for row in parent_manifest['files']:
        relative = row['path']
        if sha(PARENT / relative) != row['sha256']:
            raise ValueError(f'Parent changed: {relative}')
        original = ROOT / 'source_working' / relative
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        digest = sha(target)
        files.append(dict(path=relative, sha256=digest))
        if digest != row['sha256']:
            changed.append(relative)
    if changed != ['src/fastwam/models/wan22/fastwam.py']:
        raise ValueError(f'Unexpected source changes: {changed}')
    save(source / 'SOURCE_MANIFEST.json', dict(files=files, parent=str(PARENT),
        parent_manifest_sha256=sha(PARENT / 'SOURCE_MANIFEST.json'), changed_files=changed,
        change='Optional positional prior mask; default sampler and scheduler unchanged'))
    names = ['collect_compute.py', 'artifacts.py', 'sweep.py', 'definitions.py',
             'analyze_compute.py', 'review_compute.py', 'run_compute.sh']
    names += [p.name for p in sorted(ROOT.glob('test_*.py'))]
    names += ['INPUTS.json', 'ANALYSIS_PLAN.json']
    harness = []
    for name in names:
        shutil.copyfile(ROOT / name, destination / name)
        harness.append(dict(path=str(destination / name), sha256=sha(destination / name)))
    config = Path('/data/ckpt/FastWAM/audits/20260926_heldout_task_generalization_v1/collection/manager_config.yaml')
    shutil.copyfile(config, destination / 'collection_config.yaml')
    plan = dict(schema='prior-guided-compute-run-v1', schedule_confirmed=True, sigma_shift=5.,
        schedule='independent shifted N intervals from actual sigma=N/10 to zero',
        user_authorization='OK,我知道了,可以提交，授权',
        authorization_scope='one worker / one GPU / SPOT / computing-cluster-01e / zero retries / six-hour cap',
        source=str(source), source_manifest_sha256=sha(source / 'SOURCE_MANIFEST.json'),
        inputs=str(destination / 'INPUTS.json'), inputs_sha256=sha(destination / 'INPUTS.json'),
        collection_config=str(destination / 'collection_config.yaml'),
        collection_config_sha256=sha(destination / 'collection_config.yaml'),
        assets=str(ROOT.parent / 'fixed_n_closed_loop_20260917_assets'),
        harness_files=harness,
        output='/data/ckpt/FastWAM/audits/20260927_prior_guided_compute_v1',
        expected_measured_nfe=42460, expected_warmup_nfe=30, expected_total_nfe=42490)
    save(destination / 'RUN_PLAN.json', plan)
    # Validate using the copied collector: paths must refer to the frozen harness.
    import importlib.util
    spec = importlib.util.spec_from_file_location('frozen_collector_preflight', destination / 'collect_compute.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate_plan(destination / 'RUN_PLAN.json')
    save(ROOT / 'FROZEN_RECORD.json', dict(root=str(destination), source=str(source),
        plan_sha256=sha(destination / 'RUN_PLAN.json'), source_manifest_sha256=plan['source_manifest_sha256'],
        source_files=len(files), harness_files=len(harness), schedule_shift=5., authorized=True))
    print('PRIOR_COMPUTE_FROZEN', destination, len(files), 'source files; plan=', sha(destination / 'RUN_PLAN.json'))


if __name__ == '__main__':
    main()
