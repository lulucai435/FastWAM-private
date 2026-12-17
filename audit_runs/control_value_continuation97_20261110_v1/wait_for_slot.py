"""Yield only the identified static worker after its committed episode checkpoint."""
import os,signal,subprocess,time
from pathlib import Path
from common import ROOT,protocol,write,read,sha

def handover(static,batch):
    """Stop only the explicitly launched batch after its target episode commits."""
    if (batch/'HANDOVER.json').exists() or (batch/'exit_code.txt').exists():return
    p=protocol();target=static/'runs'/p['static_handover_task']/p['static_handover_method']/'episodes'/f'{p["static_handover_episode"]:04d}.json'
    if not target.exists():return
    row=read(target)
    assert row['manifest_sha256']==sha(static/'MANIFEST.json') and row['episode_id']==p['static_handover_episode']
    assert sha(row['video_path'])==row['video_sha256']
    root=read(batch/'RESUME_LAUNCH.json')['pid'];proc=Path('/proc')/str(root)
    if proc.exists():
        args=(proc/'cmdline').read_bytes().split(b'\0')
        assert str(static/'worker.sh').encode() in args and p['static_batch_attempt'].encode() in args,'Static worker PID identity changed'
        parents={}
        for p in Path('/proc').glob('[0-9]*'):
            try:
                status=(p/'status').read_text().splitlines()
                parents[int(p.name)]=int(next(x for x in status if x.startswith('PPid:')).split()[1])
            except (OSError,StopIteration):pass
        children={root}
        while True:
            expanded=children|{pid for pid,ppid in parents.items() if ppid in children}
            if expanded==children:break
            children=expanded
        groups=set()
        for pid in children:
            try:groups.add(os.getpgid(pid))
            except ProcessLookupError:pass
        assert os.getpgrp() not in groups
        for group in groups:
            try:os.killpg(group,signal.SIGTERM)
            except ProcessLookupError:pass
        # GNU timeout may create a separate group for its evaluator. All groups
        # above belong to descendants of this specific resume batch only.
        for _ in range(20):
            live=[]
            for pid in children:
                try:
                    text=(Path('/proc')/str(pid)/'status').read_text()
                    if '\nState:\tZ' not in text:live.append(pid)
                except OSError:pass
            if not live:break
            time.sleep(1)
        else:raise RuntimeError('Batch descendants did not terminate; refusing GPU handover')
    write(batch/'HANDOVER.json',dict(reason='Continue97 control-value experiment has priority after the prespecified committed episode',
        completed_episode_path=str(target),completed_episode_sha256=sha(target),
        completed_static_episodes=len(list((static/'runs').glob('*/*/episodes/[0-9][0-9][0-9][0-9].json'))),
        incomplete_next_episode_will_restart_from_canonical_scene=True))

def main():
    p=protocol();static=Path(p['static_resume_root']);batch=static/'jobs/0/attempts'/p['static_batch_attempt']
    start=time.monotonic()
    while time.monotonic()-start<3*3600:
        handover(static,batch)
        finished=(batch/'exit_code.txt').exists() or (batch/'HANDOVER.json').exists()
        if finished:
            used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
            assert len(used)==1
            if int(used[0])<600:
                write(ROOT/'jobs/SLOT_READY.json',dict(waited_s=time.monotonic()-start,batch_exit_code=(batch/'exit_code.txt').read_text().strip() if (batch/'exit_code.txt').exists() else None,batch_launch_sha256=sha(batch/'RESUME_LAUNCH.json'),handover=(batch/'HANDOVER.json').exists()))
                return
        write(ROOT/'jobs/QUEUE_STATUS.json',dict(status='waiting_for_static_resume_batch' if not finished else 'waiting_for_gpu_idle',batch=str(batch),waited_s=round(time.monotonic()-start)))
        time.sleep(20)
    raise TimeoutError('Static resume batch/idle GPU not ready in3h')
if __name__=='__main__':main()
