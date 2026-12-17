"""Run the CPU-only headroom report once the local acquisition finishes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    assert Path(args.attempt).name == args.attempt
    attempt = ROOT / 'attempts' / args.attempt
    status = ROOT / 'jobs' / args.attempt / 'analysis_status.json'

    def record(stage, **values):
        status.write_text(json.dumps(dict(stage=stage, time=time.time(), pid=os.getpid(),
                                         attempt=args.attempt, **values), indent=2) + '\n')
        print(stage, flush=True)

    record('waiting_for_acquisition')
    deadline = time.monotonic() + 7500
    while not (attempt / 'COMPLETE.json').exists():
        if (attempt / 'FAILED.json').exists():
            record('acquisition_failed', evidence=str(attempt / 'FAILED.json'))
            return 1
        exit_file = ROOT / 'jobs' / args.attempt / 'exit_code.txt'
        if exit_file.exists():
            record('acquisition_incomplete', exit_code=exit_file.read_text().strip())
            return 1
        if time.monotonic() >= deadline:
            record('watch_timeout')
            return 1
        time.sleep(20)
    record('analyzing')
    result = subprocess.run([sys.executable, '-B', str(ROOT / 'analyze_headroom.py'),
                             '--attempt', args.attempt], cwd=ROOT.parents[1], check=False)
    if result.returncode:
        record('analysis_failed', returncode=result.returncode)
        return result.returncode
    record('complete', report=str(attempt / 'analysis' / 'HEADROOM_ZH.md'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
