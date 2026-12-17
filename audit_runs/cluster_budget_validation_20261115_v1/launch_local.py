"""Start one detached local worker after verifying the sealed inputs."""
import argparse
import fcntl
import os
import subprocess
from common import ROOT,write,sha,verify

def main(attempt):
    assert attempt and all(c.isalnum() or c in '_-' for c in attempt)
    verify()
    if (ROOT/'jobs/COMPLETE.json').exists():raise RuntimeError('Experiment already complete')
    (ROOT/'jobs').mkdir(exist_ok=True)
    # Serialize submissions. worker.lock handles process lifetime; the attempt
    # receipt also prevents duplicate launchers racing before the shell locks.
    with (ROOT/'jobs/launch.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for receipt in (ROOT/'jobs').glob('*/LAUNCH.json'):
            import json
            prior=json.loads(receipt.read_text())
            try:os.kill(prior['pid'],0)
            except ProcessLookupError:continue
            from pathlib import Path
            cmd = (Path('/proc') / str(prior['pid']) / 'cmdline').read_bytes().split(b'\0')
            if str(ROOT/'worker.sh').encode() in cmd:
                raise RuntimeError(f"Existing worker PID {prior['pid']}; inspect {receipt}")
        out=ROOT/'jobs'/attempt
        assert not out.exists(),'Use a new attempt name'
        out.mkdir()
        with (out/'supervisor.log').open('a') as stream:
            process=subprocess.Popen(['bash',str(ROOT/'worker.sh'),attempt],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        write(out/'LAUNCH.json',dict(pid=process.pid,attempt=attempt,manifest_sha256=sha(ROOT/'MANIFEST.json'),
            mode='local_single_gpu_frozen_cluster_freshscene_pilot',parent_experiment='rescue_signal_multivariate_20261115_v1'))
        print('LOCAL_WORKER_QUEUED',process.pid,out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('attempt');main(p.parse_args().attempt)
