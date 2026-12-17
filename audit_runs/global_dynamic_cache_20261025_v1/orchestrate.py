"""Process-isolated jobs, causal dependency on frozen development selector."""
import os
from pathlib import Path
import subprocess
import sys
import time
from common import ROOT,BUDGETS,read,dump,checked,verify


def child(group,name,cmd):
    job=ROOT/'jobs'/group;start=time.time()
    p=subprocess.Popen([sys.executable,*cmd])
    while True:
        try:code=p.wait(timeout=30);break
        except subprocess.TimeoutExpired:
            info=dict(stage=name,pid=p.pid,elapsed_seconds=round(time.time()-start))
            for field in ('memory.current','memory.peak','memory.events'):
                path=Path('/sys/fs/cgroup')/field
                if path.exists():info[field]=path.read_text().strip()
            dump(job/'PROGRESS.json',info);print('HEARTBEAT',group,name,info,flush=True)
    dump(job/f'EXIT_{name}.json',dict(returncode=code,elapsed_seconds=time.time()-start))
    if code:raise RuntimeError(f'{group}/{name} exited {code}')


def main(group):
    verify();job=ROOT/'jobs'/group
    if not checked(job/'inputs'):child(group,'decode',[str(ROOT/'decode_data.py')])
    for b in BUDGETS:
        if not checked(job/f'budget_{b}'):
            child(group,f'budget_{b}',[str(ROOT/'run_stage.py'),'--group',group,'--stage','budget','--budget',str(b)])
    if group=='development':
        if not checked(ROOT/'selector'):child(group,'fit',[str(ROOT/'risk_selector.py')])
        dump(job/'RESULT.json',dict(status='selector_ready',selector=str(ROOT/'selector/SELECTOR.json')))
    else:
        for b in (0,25,50):
            if not checked(job/f'baseline_{b}'):
                child(group,f'baseline_{b}',[str(ROOT/'run_stage.py'),'--group',group,'--stage','baseline','--budget',str(b)])
        # Development usually completes first because its cohort is smaller.
        # A bounded wait never silently marks online evaluation complete.
        deadline=time.time()+600
        while not checked(ROOT/'selector') and time.time()<deadline:
            print('WAITING_FOR_FROZEN_SELECTOR',flush=True);time.sleep(30)
        if not checked(ROOT/'selector'):
            dump(job/'RESULT.json',dict(status='static_complete_waiting_for_selector',online_complete=False))
            return
        if not checked(job/'online'):
            child(group,'online',[str(ROOT/'run_stage.py'),'--group',group,'--stage','online'])
        child(group,'analysis',[str(ROOT/'analyze.py')])
        dump(job/'RESULT.json',dict(status='complete',report=str(ROOT/'results/REPORT.md')))


if __name__=='__main__':main(os.environ['AUDIT_GROUP'])
