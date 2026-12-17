"""Freeze sources and execution code before running the three missing controls."""
from common import ROOT, read, write, sha, protocol, cases, source_for_spec, canonical_pair


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Do not reseal a started experiment'
    declared = read(ROOT / 'CASES.json')
    specs = [s for task in protocol()['tasks'] for s in cases(task)]
    assert len(specs) == 3 and len({s['pair_sha256'] for s in specs}) == 3
    files = {}
    prior = ROOT.parent / 'rescue_timing_contrast_20261119_v1'
    for path, digest in read(prior / 'MANIFEST.json')['files'].items():
        assert sha(path) == digest, path
        files[path] = digest
    files[str(prior / 'MANIFEST.json')] = sha(prior / 'MANIFEST.json')
    for task in protocol()['tasks']:
        for i, spec in enumerate(cases(task)):
            assert spec['case_id'] == i and spec['start'] == 0 and spec['width'] == 1
            assert source_for_spec(spec)['success'] is False
            canonical_pair(task, i)
            files[spec['pair_path']] = spec['pair_sha256']
    for key in ('historical_catalog', 'historical_interventions'):
        path = protocol()[key]
        files[path] = sha(path)
    for p in [*ROOT.glob('*.py'), *ROOT.glob('*.json'), *ROOT.glob('*.sh'), *ROOT.glob('*.md'),
              ROOT / 'robotwin_root/script/eval_policy.py', ROOT / 'robotwin_root/script/test_render.py']:
        files[str(p.resolve())] = sha(p)
    write(ROOT / 'MANIFEST.json', dict(files=files, new_rollouts=3, independent_scenes=3,
        intervention='First plan165; every following plan97', no_outcome_based_stopping=True))
    print('SEALED', sha(ROOT / 'MANIFEST.json'), len(files), flush=True)


if __name__ == '__main__':
    main()
