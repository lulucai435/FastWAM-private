"""Bounded read-only watcher; no resubmission or resource changes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from submit import write

deadline = time.time() + 7200
errors = 0
while time.time() < deadline:
    p = subprocess.run([sys.executable, str(ROOT/'submit.py'), '--status'],
                       capture_output=True, text=True, timeout=90)
    if p.returncode:
        errors += 1
        write(ROOT/'jobs/WATCH.json', dict(state='STATUS_QUERY_ERROR', errors=errors,
              observed=time.time(), error=p.stderr[-1500:]))
        if errors >= 5:
            break
    else:
        errors = 0
        status = json.loads((ROOT/'jobs/STATUS.json').read_text())
        receipt = ROOT/'attempts/attempt1/COMPLETE.json'
        complete = receipt.exists()
        if complete:
            result = json.loads(receipt.read_text())
            assert hashlib.sha256((receipt.parent/'RESULTS.json').read_bytes()).hexdigest() == result['results_sha256']
            assert hashlib.sha256((receipt.parent/'REPORT_ZH.md').read_bytes()).hexdigest() == result['report_sha256']
        write(ROOT/'jobs/WATCH.json',dict(state=status['state'],job=status['job'],
              output_complete_and_verified=complete,observed=time.time()))
        if status['state'] in ('SUCCEEDED','FAILED','STOPPED','CANCELLED','CANCELED','SUSPENDED'):
            break
    time.sleep(30)
else:
    write(ROOT/'jobs/WATCH.json',dict(state='WATCH_DEADLINE',observed=time.time()))
