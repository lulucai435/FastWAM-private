"""Bounded read-only job monitoring; never automatically repeat a failed screen."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from submit import ROOT,write


def main(seconds):
    directory=ROOT/'jobs'; directory.mkdir(exist_ok=True)
    with (directory/'MONITOR.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.time()+seconds
        failures=0
        while time.time()<deadline:
            result=subprocess.run([sys.executable,str(ROOT/'submit.py'),'--status'],
                capture_output=True,text=True,timeout=120)
            if result.returncode:
                failures+=1
                write(directory/'MONITOR.json',dict(state='STATUS_QUERY_ERROR',errors=failures,
                    error=result.stderr[-1500:],observed=time.time()))
                if failures>=5:
                    return
            else:
                failures=0
                status=json.loads((directory/'STATUS.json').read_text())
                out=ROOT/'attempts/attempt1'
                complete=(out/'COMPLETE.json').exists()
                write(directory/'MONITOR.json',dict(**status,observed=time.time(),
                    output_complete=complete,output_failed=(out/'FAILED.json').exists(),automatic_resubmission=False))
                if status['state'] in ('SUCCEEDED','FAILED','STOPPED','CANCELLED','CANCELED','SUSPENDED'):
                    return
            time.sleep(30)
        write(directory/'MONITOR.json',dict(state='MONITOR_DEADLINE',observed=time.time(),automatic_resubmission=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,default=21600)
    args=p.parse_args();assert 0<args.seconds<=21600
    main(args.seconds)
