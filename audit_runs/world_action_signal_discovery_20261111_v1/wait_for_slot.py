"""Wait for the finite auxiliary fork, then yield only its authorized static successor."""
import os
import signal
import subprocess
import time
from pathlib import Path
from signal_common import ROOT, protocol, read, write, sha


def gpu_idle():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    assert len(rows)==1
    return int(rows[0])<600


def stop_owned(pid, static, attempt):
    proc=Path('/proc')/str(pid)
    if not proc.exists():return
    args=(proc/'cmdline').read_bytes().split(b'\0')
    assert str(static/'worker.sh').encode() in args and attempt.encode() in args,'Static PID identity mismatch'
    parents={}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            s=(p/'stat').read_text();fields=s[s.rindex(')')+2:].split();parents[int(p.name)]=int(fields[1])
        except (OSError,ValueError):pass
    children={pid}
    while True:
        expanded=children|{i for i,parent in parents.items() if parent in children}
        if expanded==children:break
        children=expanded
    groups=set()
    for child in children:
        try:groups.add(os.getpgid(child))
        except ProcessLookupError:pass
    assert os.getpgrp() not in groups
    for group in groups:
        try:os.killpg(group,signal.SIGTERM)
        except ProcessLookupError:pass
    for _ in range(30):
        active=[]
        for child in children:
            try:
                s=(Path('/proc')/str(child)/'stat').read_text();state=s[s.rindex(')')+2:].split()[0]
                if state!='Z':active.append(child)
            except OSError:pass
        if not active:return
        time.sleep(1)
    raise RuntimeError('Owned static worker did not release resources')


def main():
    p=protocol();prior=Path(p['wait_for_root']);static=Path(p['static_resume_root'])
    batch=static/'jobs/0/attempts'/p['static_batch_attempt'];start=time.monotonic()
    while time.monotonic()-start<10800:
        prior_done=(prior/'jobs/COMPLETE.json').exists() or (prior/'jobs/FAILURE.json').exists()
        launch=batch/'RESUME_LAUNCH.json'
        count=len(list(static.glob('runs/*/*/episodes/[0-9][0-9][0-9][0-9].json')))
        if prior_done and launch.exists():
            root=read(launch)['pid'];alive=(Path('/proc')/str(root)).exists()
            locks=list((ROOT.parent/'world_action_temporal_20261110_v1/cache/torch_extensions').glob('*/lock'))
            if (count>=p['static_min_completed'] or not alive) and not locks:
                if alive:
                    records=list(static.glob('runs/*/*/episodes/[0-9][0-9][0-9][0-9].json'))
                    latest=max(records,key=lambda f:f.stat().st_mtime);r=read(latest)
                    assert r['manifest_sha256']==sha(static/'MANIFEST.json') and sha(r['video_path'])==r['video_sha256']
                    stop_owned(root,static,p['static_batch_attempt'])
                    write(batch/'HANDOVER_TO_SIGNAL.json',dict(completed=count,checkpoint=str(latest),checkpoint_sha256=sha(latest),next_root=str(ROOT)))
                if gpu_idle():
                    write(ROOT/'jobs/SLOT_READY.json',dict(waited_s=time.monotonic()-start,static_completed=count,static_launch_sha256=sha(launch)))
                    return
        write(ROOT/'jobs/QUEUE_STATUS.json',dict(status='waiting_for_auxiliary_fork_and_static_checkpoint',prior_done=prior_done,static_completed=count,elapsed_s=round(time.monotonic()-start)))
        time.sleep(15)
    raise TimeoutError('Signal collection GPU slot not ready within3h')


if __name__=='__main__':main()
