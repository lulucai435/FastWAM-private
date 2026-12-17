"""Pin runtime, source collection, train-only fit and unused pilot scenes."""
from common import ROOT, SOURCE, PARENT, read, write, sha


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Create a new version after sealing'
    files = dict(read(SOURCE / 'MANIFEST.json')['files'])
    for path, digest in files.items(): assert sha(path) == digest, path
    files[str(SOURCE / 'MANIFEST.json')] = sha(SOURCE / 'MANIFEST.json')
    files[str(SOURCE / 'collection/COMPLETE.json')] = sha(SOURCE / 'collection/COMPLETE.json')
    files[str(PARENT / 'SCENES_COMPLETE.json')] = sha(PARENT / 'SCENES_COMPLETE.json')
    for path, digest in read(ROOT / 'SCENES.json')['files'].items():
        assert sha(path) == digest; files[path] = digest
    paths = [*ROOT.glob('*.py'), *ROOT.glob('*.json'), ROOT / 'worker.sh', ROOT / 'README_ZH.md',
             ROOT / 'robotwin_root/script/eval_policy.py', ROOT / 'robotwin_root/script/test_render.py',
             *ROOT.glob('deployment/*'), *ROOT.glob('benchmark/*')]
    reused = ROOT.parent / 'plan_revision_budget_20261111_v2'
    for path in (reused / 'MANIFEST.json', reused / 'benchmark/COMPLETE.json', reused / 'benchmark/RESULTS.json'):
        files[str(path)] = sha(path)
    for p in paths:
        if p.is_file(): files[str(p)] = sha(p)
    write(ROOT / 'MANIFEST.json', dict(files=files, frozen_before_pilot=True, expected_rollouts=120,
        primary='revision_vs_random_and_fixed138;SR_and_full_rollout_cost',
        fit_train_only=True, dynamic_each_inference=True))
    print('SEALED', sha(ROOT / 'MANIFEST.json'), len(files), flush=True)


if __name__ == '__main__': main()
