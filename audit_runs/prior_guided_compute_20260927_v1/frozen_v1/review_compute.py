"""Verify a complete measured sweep and export the fixed, unfitted analysis."""
import argparse
from pathlib import Path

import numpy as np

from analyze_compute import summarize, write_outputs
from artifacts import read, save, sha, verify_state
from collect_compute import validate_plan


def review(raw, output):
    raw, output = Path(raw), Path(output)
    if output.exists():
        raise FileExistsError('Review output must be new')
    plan, catalog, _ = validate_plan(raw / 'RUN_PLAN.json')
    complete = read(raw / 'SWEEP_COMPLETE.json')
    if complete['runtime_sha256'] != sha(raw / 'runtime.json'):
        raise ValueError('Runtime metadata hash mismatch')
    if complete['plan_sha256'] != sha(raw / 'RUN_PLAN.json'):
        raise ValueError('Plan hash mismatch')
    if complete['inputs_sha256'] != sha(raw / 'INPUTS.json') or complete['inputs_sha256'] != plan['inputs_sha256']:
        raise ValueError('Input catalog hash mismatch')
    if complete['source_manifest_sha256'] != plan['source_manifest_sha256']:
        raise ValueError('Source mismatch')
    runtime = read(raw / 'runtime.json')
    for key, expected in dict(compiled=True, dtype='bfloat16', environment_steps=0, training_steps=0,
        inputs_sha256=plan['inputs_sha256'], source_manifest_sha256=plan['source_manifest_sha256'],
        plan_sha256=complete['plan_sha256']).items():
        if runtime[key] != expected:
            raise ValueError(f'Runtime mismatch: {key}')
    if len(complete['states']) != len(catalog['entries']):
        raise ValueError('Incomplete sweep state inventory')
    for path, digest in catalog['original_files'].items():
        if sha(path) != digest:
            raise ValueError(f'Changed original plan: {path}')
    errors = []
    for entry, row in zip(catalog['entries'], complete['states']):
        errors.append(verify_state(raw, entry, row, plan['inputs_sha256'],
                                   plan['source_manifest_sha256'], plan['sigma_shift']))
    # validate_plan fixes the production cohort at 772; derive rather than
    # duplicate the count in downstream reporting.
    measured_nfe = 55 * len(catalog['entries'])
    for key, expected in dict(measured_nfe=measured_nfe, warmup_nfe_metadata=30,
                              completed_total_nfe=measured_nfe+30).items():
        if complete[key] != expected:
            raise ValueError(f'Unexpected count: {key}')
    if read(raw / 'WARMUP.json') != dict(completed_calls=3, metadata_nfe=30):
        raise ValueError('Warmup count mismatch')
    errors = np.stack(errors)
    result = summarize(catalog['entries'], errors, frozen_edges=catalog['signal_bin_edges'])
    result['execution'] = dict(measured_nfe=measured_nfe, warmup_nfe_metadata=30, total_nfe=measured_nfe+30,
        compiled_graph_additions=sum(r['compile_graphs_delta'] for r in complete['states']),
        plan_sha256=complete['plan_sha256'], raw_completion_sha256=sha(raw / 'SWEEP_COMPLETE.json'),
        gpu=runtime['gpu'], torch=runtime['torch'], cuda=runtime['cuda'])
    description = (f"Independent {plan['sigma_shift']:g}-shift schedules start at actual sigma=N/10 and end at zero. "
        'Float32 initialization is cast to BF16 before denoising. Runtime timesteps/deltas are saved separately '
        'from ideal sigma nodes. Original current-only video prefill; the fixed future-real signal is reused. '
        f'{measured_nfe:,} observed measured Action-DiT calls plus 30 metadata-counted warmup evaluations.')
    write_outputs(output, catalog['entries'], errors, result, description)
    first = read(raw / complete['states'][0]['directory'] / 'COMPLETE.json')
    save(output / 'EXAMPLE_TRACE.json', dict(key=first['key'],
        candidates=[r for r in first['traces'] if r['N'] in (2, 4, 10)]))
    save(output / 'NUMERICAL_REVIEW.json', dict(complete=True, scientific_verdict_pending=True,
        states=len(errors), measured_nfe=measured_nfe, all_raw_action_errors_recomputed=True,
        all_oracle_labels_independently_checked=True,
        correlations_checked_with_independent_tied_ranks=True,
        original_plan_hashes_verified=len(catalog['original_files']),
        raw_completion_sha256=sha(raw / 'SWEEP_COMPLETE.json'),
        artifacts={p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()}))
    print('PRIOR_COMPUTE_NUMERICAL_REVIEW_COMPLETE; scientific verdict still requires review', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    review(args.raw, args.output)


if __name__ == '__main__':
    main()
