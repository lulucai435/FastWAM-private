"""Finite local queue: finish owned experiments, add guards, confirm frozen rules.

Does not stop any existing worker. Uses GPU only after all known local workers
have exited and the device is idle. Every stage has a deadline and a receipt.
"""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from rescue_common import ROOT, SOURCE, read, write, sha

GUARD=ROOT.parent/'rescue_signal_guards_20261112_v1'
STATIC=ROOT.parent/'corrected_budget_sr_20261109_v1'
PYTHON=Path('/data/code/FastWAM/.venv/bin/python')


def active_workers():
    targets={str(r/'worker.sh').encode() for r in (SOURCE,GUARD,STATIC)}
    active=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:args=set((p/'cmdline').read_bytes().split(b'\0'))
        except OSError:continue
        if args&targets:active.append(int(p.name))
    return active


def wait_for_idle(stage,deadline,require_rescue_complete=False):
    while True:
        if time.monotonic()>deadline:raise TimeoutError(stage)
        active=active_workers()
        usage=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
        assert len(usage)==1
        ready=(SOURCE/'jobs/COMPLETE.json').exists() or not require_rescue_complete
        write(ROOT/'jobs/QUEUE_PROGRESS.json',dict(stage=stage,active_worker_pids=active,
              gpu_mib=int(usage[0]),rescue_complete=(SOURCE/'jobs/COMPLETE.json').exists(),updated_unix=time.time()))
        if ready and not active and int(usage[0])<600:return
        time.sleep(20)


def run(cmd,log,timeout=1800):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        p=subprocess.Popen([str(x) for x in cmd],cwd=ROOT,stdin=subprocess.DEVNULL,
                           stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:code=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            raise
    assert code==0,(cmd,code,log)


def prepare_batch(source,name):
    dest=ROOT.parent/name
    dest.mkdir(exist_ok=False)
    for f in ['rescue_common.py','build_dataset.py','collect_features.py','explore_candidates.py',
              'analyze.py','confirm_rules.py','SPEC.json']:
        text=(ROOT/f).read_text()
        if f=='rescue_common.py':text=text.replace("'low97_rescue_20261112_v2'",repr(source.name))
        (dest/f).write_text(text)
    run([PYTHON,dest/'build_dataset.py'],dest/'jobs/build.log')
    old_ids={r['state_id'] for r in read(ROOT/'STATES.json')['rows']}
    states=read(dest/'STATES.json');states['rows']=[r for r in states['rows'] if r['state_id'] not in old_ids]
    labels=read(dest/'LABELS.json');labels['rows']=[r for r in labels['rows'] if r['state_id'] not in old_ids]
    write(dest/'STATES.json',states);write(dest/'LABELS.json',labels)
    snap=read(dest/'SNAPSHOT.json');rows=labels['rows']
    snap.update(states=len(rows),positive=sum(r['delta_sr']>0 for r in rows),ties=sum(r['delta_sr']==0 for r in rows),
                harmful=sum(r['delta_sr']<0 for r in rows),groups=sorted({r['group'] for r in rows}),
                excluded_discovery_state_ids=sorted(old_ids),frozen_rules_sha256=sha(ROOT/'FROZEN_RULES.json'))
    write(dest/'SNAPSHOT.json',snap)
    head=(ROOT/'worker.sh').read_text().split('cd "$DYNAMIC_BASE/source"')[0].replace(str(ROOT),str(dest))
    body='''cd "$DYNAMIC_BASE/source"
python -u "$DYNAMIC_ROOT/collect_features.py"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u "$DYNAMIC_ROOT/confirm_rules.py"
'''
    (dest/'worker.sh').write_text(head+body)
    files={str(p):sha(p) for p in dest.iterdir() if p.is_file()}
    write(dest/'COLLECTION_MANIFEST.json',dict(files=files))
    return dest,len(rows)


def main():
    for p,h in read(ROOT/'QUEUE_MANIFEST.json')['files'].items():assert sha(p)==h,p
    with (ROOT/'jobs/queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+43200
        wait_for_idle('wait_existing_rescue_and_static',deadline,require_rescue_complete=True)
        write(ROOT/'jobs/QUEUE_PROGRESS.json',dict(stage='run_success_guards',maximum_rollouts=14,updated_unix=time.time()))
        run(['bash',GUARD/'worker.sh','local_20261112_01'],GUARD/'jobs/queue_supervisor.log',timeout=11000)
        assert (GUARD/'jobs/COMPLETE.json').exists()
        # The guard worker honors the earlier static-resume authorization.
        wait_for_idle('wait_static_after_guards',deadline)
        completed=[]
        for source,name in [(SOURCE,'rescue_signal_confirmation_20261112_v1'),
                            (GUARD,'rescue_signal_guard_confirmation_20261112_v1')]:
            dest,n=prepare_batch(source,name)
            if n:
                wait_for_idle('collect_'+name,deadline)
                write(ROOT/'jobs/QUEUE_PROGRESS.json',dict(stage='collect_frozen_confirmation',batch=str(dest),states=n,updated_unix=time.time()))
                run(['bash',dest/'worker.sh','local_20261112_01'],dest/'jobs/queue_supervisor.log',timeout=1800)
                assert (dest/'results/CONFIRMATION_COMPLETE.json').exists()
            else:write(dest/'results/NO_NEW_STATES.json',dict(states=0))
            completed.append(dict(batch=str(dest),states=n))
        write(ROOT/'jobs/QUEUE_COMPLETE.json',dict(batches=completed,guard_complete_sha256=sha(GUARD/'jobs/COMPLETE.json'),
                                                 frozen_rules_sha256=sha(ROOT/'FROZEN_RULES.json')))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(ROOT/'jobs/QUEUE_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
