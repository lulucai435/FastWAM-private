"""Start one detached approved local experiment with duplicate protection."""
import argparse
import fcntl
import os
import subprocess
from pathlib import Path
from run_common import ROOT,write,sha,verify,read


def main(attempt):
    assert attempt and all(c.isalnum() or c in '_-' for c in attempt)
    verify()
    if (ROOT/'jobs/0/COMPLETE.json').exists():raise RuntimeError('Experiment already complete')
    (ROOT/'jobs').mkdir(exist_ok=True)
    with (ROOT/'jobs/launch.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for receipt in (ROOT/'jobs').glob('*/LAUNCH.json'):
            prior=read(receipt)
            try:
                os.kill(prior['pid'],0)
                cmd=(Path('/proc')/str(prior['pid'])/'cmdline').read_bytes().split(b'\0')
            except (ProcessLookupError,FileNotFoundError):continue
            if str(ROOT/'worker.sh').encode() in cmd:raise RuntimeError(f"Worker {prior['pid']} already active")
        out=ROOT/'jobs'/attempt
        assert not out.exists(),'Use a new attempt name'
        out.mkdir()
        with (out/'supervisor.log').open('a') as stream:
            child=subprocess.Popen(['bash',str(ROOT/'worker.sh'),attempt],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        write(out/'LAUNCH.json',dict(pid=child.pid,attempt=attempt,manifest_sha256=sha(ROOT/'MANIFEST.json'),
                                  mode='local_single_gpu_terminal97_no_coverage_sr'))
        print('LOCAL_WORKER_STARTED',child.pid,out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('attempt');main(p.parse_args().attempt)
