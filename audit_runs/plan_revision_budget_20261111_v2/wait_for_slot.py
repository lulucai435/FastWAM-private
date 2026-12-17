"""Yield the authorized static worker at an episode checkpoint, then use its GPU."""
import subprocess
import time
from pathlib import Path
from common import ROOT, protocol, read, write, sha
from stop_owned import stop_owned


def alive(pid):
    try:
        s = (Path('/proc') / str(pid) / 'stat').read_text()
        return s[s.rindex(')') + 2:].split()[0] != 'Z'
    except OSError: return False


def main():
    p = protocol(); static = Path(p['static_resume_root']); launch = Path(p['static_launch_path'])
    start = time.monotonic(); stopped = False
    while time.monotonic() - start < 10800:
        count = len(list(static.glob('runs/*/*/episodes/[0-9][0-9][0-9][0-9].json')))
        pid = read(launch)['pid']; active = alive(pid)
        if active:
            args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
            active = str(static / 'worker.sh').encode() in args and p['static_batch_attempt'].encode() in args
        locks = list((ROOT.parent / 'world_action_temporal_20261110_v1/cache/torch_extensions').glob('*/lock'))
        if not locks and (count >= p['static_min_completed'] or not active):
            if active and not stopped:
                latest = max(static.glob('runs/*/*/episodes/[0-9][0-9][0-9][0-9].json'), key=lambda f:f.stat().st_mtime)
                r = read(latest)
                assert r['manifest_sha256'] == sha(static / 'MANIFEST.json')
                assert sha(r['video_path']) == r['video_sha256']
                stop_owned(pid, static, p['static_batch_attempt']); stopped = True
                write(launch.parent / 'HANDOVER_TO_REVISION.json', dict(completed=count, checkpoint=str(latest),
                     checkpoint_sha256=sha(latest), next_root=str(ROOT)))
            used = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).splitlines()
            assert len(used) == 1
            if int(used[0]) < 600:
                write(ROOT / 'jobs/SLOT_READY.json', dict(static_completed=count, waited_s=time.monotonic()-start,
                      static_launch_sha256=sha(launch)))
                return
        write(ROOT / 'jobs/QUEUE_STATUS.json', dict(static_completed=count, target_completed=p['static_min_completed'],
              static_process_alive=active, extension_locks=[str(x) for x in locks], elapsed_s=round(time.monotonic()-start)))
        time.sleep(15)
    raise TimeoutError('GPU checkpoint handover exceeded3h')


if __name__ == '__main__': main()
