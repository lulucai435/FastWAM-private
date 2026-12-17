"""Pin existing calibration-only masks; no model outputs are consulted."""
import hashlib

from experiment_io import ROOT, read, sha, write


def main():
    assert not (ROOT / 'SCHEDULES.json').exists()
    assert not (ROOT / 'MANIFEST.json').exists()
    previous = ROOT.parent / 'acs_allocation_20261101_v1'
    probe = ROOT.parent / 'global50_position_probe_20261103_v1'
    bank = read(previous / 'SCHEDULES.json')
    assert sha(previous / 'SCHEDULES.json') == read(previous / 'MANIFEST.json')['files'][str(previous / 'SCHEDULES.json')]
    candidates = read(probe / 'CANDIDATES.json')
    old = {a['name']: a for a in bank['arms']}
    arms = []

    def add(name, source, file, source_name, diagnostic=False):
        mask = source['mask']
        assert len(mask) == 10 and all(len(r) == 30 for r in mask)
        assert all(type(v) is bool for row in mask for v in row)
        assert not any(mask[0]) and not any(mask[1][:3])
        assert all(not all(row) for row in mask)
        calls = sum(not v for row in mask for v in row)
        arm = dict(name=name, mask=mask, calls=calls, cache_dtype='bfloat16',
            mask_sha256=hashlib.sha256(bytes(v for row in mask for v in row)).hexdigest(),
            calls_per_step=[sum(not v for v in row) for row in mask],
            updates_per_layer=[sum(not row[l] for row in mask) for l in range(30)],
            source_file=str(file), source_name=source_name, diagnostic_only=diagnostic)
        expected = source.get('calls', source.get('action_layer_calls'))
        assert calls == expected, name
        arms.append(arm)

    for name in ('full', 'global50', 'global60', 'exchange1',
                 'qfixed_weighted_b124', 'qfixed_weighted_b138'):
        add(name, old[name], previous / 'SCHEDULES.json', name, name in ('full', 'global60'))
    weighted165 = next(r for r in candidates['milp_references'] if r['name'] == 'g50_qfixed_weighted_b165')
    add(weighted165['name'], weighted165, probe / 'CANDIDATES.json', weighted165['name'])
    for kind in ('exchange1', 'restore1'):
        for objective in ('plain', 'weighted'):
            row = candidates['exhaustive_single_changes'][objective][kind]['top5'][0]
            add(f'g50_{kind}_{objective}', row, probe / 'CANDIDATES.json', row['name'], kind == 'restore1')
    assert len(arms) == 11 and len({r['name'] for r in arms}) == 11
    groups = {'124': ['qfixed_weighted_b124'],
              '138': ['qfixed_weighted_b138', 'exchange1'],
              '165': ['global50', 'g50_qfixed_weighted_b165',
                      'g50_exchange1_plain', 'g50_exchange1_weighted']}
    lookup = {a['name']: a for a in arms}
    for cost, names in groups.items():
        assert all(lookup[n]['calls'] == int(cost) for n in names)
    provenance = dict(bank['provenance']['files'])
    provenance.update(candidates['source_provenance']['files'])
    for p in (previous / 'MANIFEST.json', previous / 'SCHEDULES.json',
              probe / 'CANDIDATES.json', probe / 'prepare_candidates.py', __import__('pathlib').Path(__file__)):
        provenance[str(p.resolve())] = sha(p)
    write(ROOT / 'SCHEDULES.json', dict(arms=arms, policy_groups=groups,
        reference_candidate='global50', primary_mean_calls=138, secondary_mean_calls=150,
        max_policy_calls=165, provenance=dict(files=provenance),
        mask_selection='Original calibration similarities only. Weighted objective motivated by prior exploratory results; no new state labels read here.',
        policy_bank_selection='One representative at each cost chosen only on validation action error, frozen identically for every selector before unseen-task collection.',
        restore_scope='166-call restore variants are diagnostic only and cannot enter a policy capped at165.',
        common_prefix='step0 all30 layers plus step1 layers0..2, exactly33 fresh calls included in every arm total.',
        cost_scope='Actual fresh action-layer calls; not total collection cost and not deployment latency.'))
    print('SCHEDULES_PREPARED', len(arms), groups, flush=True)


if __name__ == '__main__':
    main()
