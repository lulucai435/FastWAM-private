import os
import signal
import time
from pathlib import Path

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

