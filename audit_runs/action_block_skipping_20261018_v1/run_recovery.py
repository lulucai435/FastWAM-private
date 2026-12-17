"""Finite sequential GPU experiment, isolated process per method, then strongest-mode skips."""
import argparse
import csv
import json
import os
import signal
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--enable-block-skipping-audit', action='store_true', required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    if not args.attempt.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Unsafe attempt name')
    out = ROOT/'attempts'/args.attempt
    out.mkdir(parents=True, exist_ok=False)
    statuses = []
    active = [None]
    def terminate(signum, frame):
        child = active[0]
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        (out/'INTERRUPTED.json').write_text(json.dumps({'signal':signum, 'status':'incomplete'})+'\n')
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    def run(mode, variant='full', fraction=0.):
        name = f'{mode}_{variant}' + (f'_{int(fraction*100)}' if fraction else '')
        command = [sys.executable, '-u', str(ROOT/'benchmark.py'), '--enable-block-skipping-audit',
                   '--attempt-dir', str(out), '--mode', mode, '--variant', variant,
                   '--fraction', str(fraction)]
        started = time.time()
        with (out/f'{name}.log').open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            active[0] = process
            try:
                rc = process.wait(timeout=1800 if 'compile' in mode else 900)
                reason = None
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait()
                rc, reason = -1, 'Per-method setup/benchmark time limit; not proof of incompatibility'
        active[0] = None
        statuses.append(dict(method=name, returncode=rc, reason=reason, elapsed_seconds=time.time()-started,
                             command=command, complete=(out/name/'COMPLETE.json').exists()))
        (out/'method_status.json').write_text(json.dumps(statuses, indent=2)+'\n')
        print('METHOD_EXIT', name, rc, flush=True)
        return statuses[-1]['complete']
    if not run('eager'):
        raise RuntimeError('Full-Eager failed; cannot compare methods')
    if not run('compile_graph'):
        raise RuntimeError('Recovery Full Compile+Graph failed')
    runtime = json.loads((out/'compile_graph_full'/'runtime_config.json').read_text())
    if not runtime['numerically_valid_full']:
        raise RuntimeError('Recovery Full Compile+Graph failed numerical gate')
    provenance = dict(mode='compile_graph', selection_attempt='a4_01e02',
                      scope='Recovery: two same-allocation Full baselines and six Compile+Graph skip methods',
                      revalidated_on_current_allocation=True)
    (out/'strong_baseline.json').write_text(json.dumps(provenance, indent=2)+'\n')
    (out/'RECOVERY_SCOPE.json').write_text(json.dumps(provenance, indent=2)+'\n')
    modes = ['compile_graph']
    for mode in modes:
        for fraction in [.25, .5, .75]:
            for variant in ['bypass', 'cached']:
                run(mode, variant, fraction)
    subprocess.run([sys.executable, str(ROOT/'analyze.py'), str(out)], check=True)
    report = out/'REPORT.md'
    report.write_text('> Recovery scope: two Full baselines and six Compile+Graph skip methods. '
                      'Four-mode baseline selection and Eager skip measurements are in a4_01e02. '
                      'All speedup ratios in this report use this recovery allocation only.\n\n'+report.read_text())
    print('RECOVERY_FINISHED', out, flush=True)


if __name__ == '__main__':
    main()
