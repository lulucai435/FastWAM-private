"""Run finite stages, resuming only completed and hash-verified artifacts."""
import subprocess
import sys
import uuid

import budget_selectors as selectors
import evaluate
from experiment_io import ROOT, read, sha, write


def command(script, *arguments):
    subprocess.run([sys.executable, '-u', str(ROOT / script), *map(str, arguments)], check=True)


def dataset_ready(path, splits):
    if not (path / 'DATASET.json').exists():
        return False
    meta, _ = evaluate.load_dataset(path, set(splits))
    for filename, expected in meta['source_hashes'].items():
        assert sha(filename) == expected, filename
    print('VERIFIED_EXISTING_DATASET', path, flush=True)
    return True


def fit_ready(path):
    if (path / 'FIT_COMPLETE.json').exists():
        fit = selectors.load_frozen_fit(path)
        assert fit['development_dataset_path'] == str(ROOT / 'development_dataset')
        assert fit['candidate_source_sha256'] == sha(ROOT / 'SCHEDULES.json')
        print('VERIFIED_EXISTING_FIT', path, flush=True)
        return True
    if path.exists() and any(path.iterdir()):
        destination = ROOT / 'jobs/recovery' / f'partial_fit_{uuid.uuid4()}'
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)
        write(destination / 'RECOVERY.json', dict(reason='No completed fit receipt; preserve partial output before refitting development only.',
              original_path=str(path), test_labels_used=False))
        print('PRESERVED_PARTIAL_FIT', destination, flush=True)
    return False


def result_ready():
    path = ROOT / 'results'
    if not (path / 'COMPLETE.json').exists():
        return False
    receipt = read(path / 'COMPLETE.json')
    assert receipt['complete']
    for filename, expected in receipt['files'].items():
        assert sha(path / filename) == expected, filename
    assert receipt['fit_sha256'] == sha(ROOT / 'fit/FIT.json')
    assert receipt['test_dataset_sha256'] == evaluate.dataset_identity(ROOT / 'test_dataset')
    print('VERIFIED_EXISTING_RESULTS', path, flush=True)
    return True


def main():
    command('collect.py', '--stage', 'development')
    development = ROOT / 'development_dataset'
    if not dataset_ready(development, ('train', 'validation')):
        command('evaluate.py', 'aggregate', '--root', ROOT, '--splits', 'train', 'validation', '--output', development)
    if not fit_ready(ROOT / 'fit'):
        command('evaluate.py', 'fit', '--dataset', development, '--output', ROOT / 'fit')
    command('collect.py', '--stage', 'test_unseen', '--fit-dir', ROOT / 'fit')
    test = ROOT / 'test_dataset'
    if not dataset_ready(test, ('test', 'test_unseen')):
        command('evaluate.py', 'aggregate', '--root', ROOT, '--splits', 'test', 'test_unseen', '--output', test)
    if not result_ready():
        command('evaluate.py', 'evaluate', '--dataset', test, '--fit', ROOT / 'fit', '--output', ROOT / 'results')
    write(ROOT / 'jobs/PIPELINE_COMPLETE.json', dict(complete=True,
        results_receipt_sha256=sha(ROOT / 'results/COMPLETE.json'),
        fit_receipt_sha256=sha(ROOT / 'fit/FIT_COMPLETE.json'),
        manifest_sha256=sha(ROOT / 'MANIFEST.json')))
    print('PIPELINE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
