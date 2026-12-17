"""Freeze the predeclared cache-cliff cohort and finite single-GPU plan."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'budget_indicators_20261028_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    assert not (ROOT / 'MANIFEST.json').exists(), 'Already sealed'
    rows, source_pins = [], {}
    for group in ('development', 'test'):
        source = SOURCE / 'jobs/world' / group / 'inputs/INPUTS.json'
        source_pins[str(source)] = sha(source)
        available = read(source)
        if group == 'development':
            selected = []
            for task in range(12):
                candidates = sorted((r for r in available if r['split'] == 'validation'
                                     and r['task_index'] == task), key=lambda r: r['frame_index'])
                assert len(candidates) >= 3
                selected.extend(candidates[i] for i in (0, len(candidates) // 2, len(candidates) - 1))
        else:
            selected = available
        for old in selected:
            row = dict(old)
            archive = SOURCE / 'collected/world' / group / f"{row['id']:05d}"
            receipt = read(archive / 'COMPLETE.json')
            assert receipt['manifest_sha256'] == sha(SOURCE / 'MANIFEST.json')
            assert receipt['input_sha256'] == row['observation_sha256']
            assert sha(row['file']) == row['observation_sha256']
            for name, digest in receipt['files'].items():
                assert sha(archive / name) == digest
            row['archive_dir'] = str(archive)
            rows.append(row)
    assert sum(r['split'] == 'validation' for r in rows) == 36
    assert sum(r['split'] == 'test' for r in rows) == 142
    assert len({(r['split'], r['id']) for r in rows}) == len(rows)
    dump(ROOT / 'COHORT.json', dict(rows=rows, selection='validation: first/middle/last by frame per task; test: all142',
         source_pins=source_pins, data_reused=True, test_offset=460, validation_offset=240,
         task_generalization_test=False, total_states=len(rows)))
    dump(ROOT / 'PROTOCOL.json', dict(
        purpose='Separate compute reduction from refresh-layout changes around Global50–60.',
        authorization='User: 你去做吧; accepted fine budgets, nested deletions, and targeted restore/swap diagnostics.',
        metrics=['normalized first8 x14 action RMSE versus same-backend Full', 'median/P90/P99',
                 'per-state error ratio to Global50', 'task-cluster bootstrap of paired task-mean differences'],
        standard_budgets=[50, 52, 54, 56, 58, 60],
        calibration='Only original36 calibration states and their frozen residual cosine similarities.',
        nested='Greedy least similarity-loss deletion from Global50; equal total calls to standard ACS, layer quotas may differ.',
        interventions='Predeclared G60 restorations and equal-cost swaps toward G50; step-group restoration localization.',
        protections='All step0 layers, step1 first3 layers, and at least one update per denoising step.',
        evaluation='All arms on all selected validation and reused test states; no test-selected deployment winner.',
        gates='Verify input hashes; fresh Full/G50/G60 match archive exactly; count actual executed updates; finite outputs; resume hashes.',
        limits=['Reused episodes, exploratory only; one episode/task/split.',
                'Layer calls exclude upstream, feature and scheduling costs; no speedup claim.',
                'No closed-loop SR is measured; RMSE is not a success threshold.',
                'Restoration adds compute unless explicitly labeled equal-cost swap.',
                'Failure of the tested nested schedule does not prove a universal compute lower bound.'],
        training=False, rollout=False, production_changes=False, max_running_seconds=14400))
    plan = read(SOURCE / 'jobs/world/plan.json')
    plan.update(name='fastwam-cache-cliff-20261029-v1',
                command=f'timeout --signal=TERM --kill-after=60s 14400 bash {ROOT}/worker.sh',
                max_running_seconds=14400, retries=0,
                authorization='User approved this fine-budget/nested/restore diagnostic: 你去做吧',
                scope='One GPU; 36 validation +142 reused test states; predeclared offline arms; no training or rollout')
    dump(ROOT / 'jobs/plan.json', plan)
    print('PREPARED', len(rows), 'states')


if __name__ == '__main__':
    main()
