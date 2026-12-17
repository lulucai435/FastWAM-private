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
    for mode in ['compile', 'graph', 'compile_graph']:
        run(mode)
    candidates = []
    for mode in ['eager', 'compile', 'graph', 'compile_graph']:
        folder = out/f'{mode}_full'
        if (folder/'COMPLETE.json').exists():
            runtime = json.loads((folder/'runtime_config.json').read_text())
            if runtime['numerically_valid_full']:
                with (folder/'latency_results.csv').open() as f:
                    wall = statistics.mean(float(r['wall_ms']) for r in csv.DictReader(f))
                candidates.append((wall, mode))
    fastest = min(candidates)[1]
    (out/'strong_baseline.json').write_text(json.dumps(dict(mode=fastest, valid_candidates=candidates), indent=2)+'\n')
    modes = ['eager'] + ([fastest] if fastest != 'eager' else [])
    for mode in modes:
        for fraction in [.25, .5, .75]:
            for variant in ['bypass', 'cached']:
                run(mode, variant, fraction)
    subprocess.run([sys.executable, str(ROOT/'analyze.py'), str(out)], check=True)
    print('AUDIT_FINISHED', out, flush=True)


if __name__ == '__main__':
    main()
