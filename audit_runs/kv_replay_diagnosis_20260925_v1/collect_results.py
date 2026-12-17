"""CPU-only artifact verification and cross-process diagnostic comparisons."""
import itertools
import math
import re
import tarfile
from pathlib import Path

import torch

from diagnostic_helpers import HERE, RAW, compare_kv, difference, read, save, sha

ROOT = Path('/data/ckpt/FastWAM/audits/20260925_kv_replay_diagnosis_v1')
CASES = ('recovery_0', 'historical_0', 'recovery_1', 'historical_1')


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def check_stats(actual, expected):
    # Only recomputed float64 summary reductions allow roundoff across CPU
    # thread counts. Exact tensor/changed-element gates remain exact.
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            check_stats(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            check_stats(a, b)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def main():
    torch.set_num_threads(2)
    old = read(RAW / 'state0001.json')
    old_action = torch.tensor(old['replayed_action'], dtype=torch.float32)
    references = {}
    for kind, entry in [('current', old['current']), ('future1', next(e for e in old['future'] if e['seed'] == 71))]:
        path = RAW / 'kv' / entry['file']
        assert sha(path) == entry['sha256']
        references[kind] = load(path)['kv']
    report = dict(job_id='pt-wiebllrm', artifact_hashes_verified=0, cases={}, cross_process={}, compiler={})
    firsts, traces, probes, sources = {}, {}, {}, {}
    for case in CASES:
        folder = ROOT / case
        r = read(folder / 'DIAGNOSIS_COMPLETE.json')
        assert r['execution_complete']
        assert r['counts'] == read(folder / 'COUNTS.json') == dict(warmup_calls=3, measured_joint_calls=8, cached_action_probes=3, completed_action_nfe=140)
        for item in r['artifacts']:
            assert sha(folder / item['file']) == item['sha256']
            report['artifact_hashes_verified'] += 1
        assert sha(folder / 'compiler_sources.tar.gz') == r['compiler_sources_sha256']
        first = load(folder / 'first.pt')
        firsts[case] = first
        row = next(x for x in r['production_calls'] if x['label'] == 'first')
        check_stats(difference(first['action'], old_action), row['action_vs_old'])
        for kind in references:
            check_stats(compare_kv(first[kind], references[kind]), row[kind + '_vs_old'])
        for label in ('repeat', 'traced', 'after_prefix'):
            sample = load(folder / (label + '.pt'))
            for field in ('action', 'current', 'future1', 'context', 'context_mask', 'first_frame_latents'):
                assert torch.equal(first[field], sample[field]), (case, label, field)
            if label == 'traced':
                traces[case] = sample['action_steps']
                assert len(traces[case]) == 10
        probes[case] = {}
        for name, expected in r['probes'].items():
            probe = load(folder / (name + '.pt'))
            check_stats(difference(probe['action'], old_action), expected['action_vs_old'])
            check_stats(difference(probe['action'], first['action']), expected['action_vs_first'])
            assert len(probe['steps']) == 10
            probes[case][name] = probe
        assert torch.equal(probes[case]['new_kv_compiled']['action'], first['action'])
        assert all(torch.equal(a[k], b[k]) for a, b in zip(traces[case], probes[case]['new_kv_compiled']['steps']) for k in ('input', 'timestep', 'velocity'))
        report['cases'][case] = dict(counts=r['counts'], action_vs_old=row['action_vs_old'],
            current_first_different_layer=row['current_vs_old']['first_different_layer'],
            future_first_different_layer=row['future1_vs_old']['first_different_layer'],
            current_l19_V=row['current_vs_old']['layers'][19]['V'],
            future_l19_V=row['future1_vs_old']['layers'][19]['V'],
            repeats_exact=True, trace_faithful=True, new_kv_probe_faithful_at_all_steps=True,
            input_checks_passed=all(x['input_checks_passed'] for x in r['production_calls']), probes=r['probes'])
        inventory = {x['path']: x['sha256'] for x in read(folder / 'COMPILER_SOURCES.json')}
        code = []
        with tarfile.open(folder / 'compiler_sources.tar.gz') as archive:
            import hashlib
            for member in archive.getmembers():
                data = archive.extractfile(member).read()
                assert hashlib.sha256(data).hexdigest() == inventory[member.name]
                if member.name.endswith('.py') and b'def call(' in data:
                    text = data.decode()
                    text = re.sub(r'^# kernel path:.*$', '', text, flags=re.M)
                    text = text.replace('r0_mask & xmask', 'xmask & r0_mask')
                    code.append((member.name, text))
        code.sort(key=lambda x: len(x[1]))
        assert len(code) == 3
        sources[case] = code
        report['compiler'][case] = dict(graph_paths=[x[0] for x in code],
            action_head_padding_7_to_8=['constant_pad_nd_default' in x[1] for x in code[1:]])
        print('VERIFIED', case, flush=True)
    for a, b in itertools.combinations(CASES, 2):
        for field in ('context', 'context_mask', 'first_frame_latents'):
            assert torch.equal(firsts[a][field], firsts[b][field])
        for field in ('initial_noise', 'initial_flow_state', 'timesteps', 'deltas'):
            assert torch.equal(firsts[a]['sampling'][field], firsts[b]['sampling'][field])
        old_a, old_b = probes[a]['old_kv_compiled'], probes[b]['old_kv_compiled']
        report['cross_process'][a + '__' + b] = dict(
            action=difference(firsts[a]['action'], firsts[b]['action']),
            current=compare_kv(firsts[a]['current'], firsts[b]['current']),
            future1=compare_kv(firsts[a]['future1'], firsts[b]['future1']),
            old_kv_action=difference(old_a['action'], old_b['action']),
            old_kv_first_step_input_exact=torch.equal(old_a['steps'][0]['input'], old_b['steps'][0]['input']),
            old_kv_first_step_velocity=difference(old_a['steps'][0]['velocity'], old_b['steps'][0]['velocity']),
            normalized_graphs_equal=[x[1] == y[1] for x, y in zip(sources[a], sources[b])])
    report['completed_action_nfe'] = sum(x['counts']['completed_action_nfe'] for x in report['cases'].values())
    report['verification_passed'] = True
    report['exact_upstream_kernel_cause_proven'] = False
    save(HERE / 'COLLECTED_RESULTS.json', report)
    print('COLLECTION_VERIFIED', report['artifact_hashes_verified'], report['completed_action_nfe'], flush=True)


if __name__ == '__main__':
    main()
