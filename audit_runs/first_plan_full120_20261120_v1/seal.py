"""Freeze the complete cohort, all baseline identities, and runtime files."""
from common import ROOT, read, write, sha, cases, protocol, canonical_pair, load_source, load_reused


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Never reseal a running experiment'
    declared = read(ROOT / 'CASES.json')
    assert len(declared['all_scenes']) == 120 and len(declared['reused']) == 8
    assert len({(s['task'], s['pair_sha256']) for s in declared['all_scenes']}) == 120
    assert sum(len(cases(t)) for t in protocol()['tasks']) == 112
    files = {}
    for prior in ('low97_rescue_20261112_v2', 'corrected_budget_sr_20261109_v1'):
        manifest = ROOT.parent / prior / 'MANIFEST.json'
        for path, digest in read(manifest)['files'].items():
            assert sha(path) == digest, path
            files[path] = digest
        files[str(manifest)] = sha(manifest)
    for spec in declared['all_scenes']:
        assert spec['start'] == 0 and spec['width'] == 1
        assert sha(spec['pair_path']) == spec['pair_sha256']
        files[spec['pair_path']] = spec['pair_sha256']
        for key in ('source_control', 'source_global50'):
            row = load_source(spec, key)
            source = spec[key]
            files[source['path']] = source['sha256']
            for path in (row['video_path'], row['pair_path']):
                files[path] = sha(path)
        if spec['execution'] == 'reused':
            load_reused(spec)
            source = spec['source_intervention']
            files[source['path']] = source['sha256']
        else:
            canonical_pair(spec['task'], spec['case_id'])
    assert sum(load_reused(s)['success'] for s in declared['reused']) == 5
    for relative in ('corrected_budget_sr_20261109_v1/results/EPISODES.csv',
                     'cache_repair_rollout_20261030_v2/results/EPISODES.csv'):
        path = ROOT.parent / relative
        files[str(path)] = sha(path)
    for p in [*ROOT.glob('*.py'), *ROOT.glob('*.sh'), *ROOT.glob('*.json'),
              ROOT / 'robotwin_root/script/eval_policy.py', ROOT / 'robotwin_root/script/test_render.py']:
        files[str(p.resolve())] = sha(p)
    write(ROOT / 'MANIFEST.json', dict(files=files, new_rollouts=112, reused_rollouts=8,
        total_scenes=120, fixed_policy='first165_then97', no_outcome_based_stopping=True))
    print('SEALED', sha(ROOT / 'MANIFEST.json'), len(files), flush=True)


if __name__ == '__main__':
    main()
