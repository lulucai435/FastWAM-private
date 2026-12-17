"""Resume the original static replica with unchanged source, masks and canonical episodes."""
import os,subprocess,time
from pathlib import Path
from rescue_common import ROOT,write,sha,read
def protocol():return read(ROOT/"PROTOCOL.json")
def main():
    static=Path(protocol()['static_resume_root']);attempt=protocol()['static_after_attempt']
    if len(list(static.glob('runs/*/*/episodes/[0-9][0-9][0-9][0-9].json')))>=240:
        write(ROOT/'jobs/STATIC_ALREADY_COMPLETE.json',dict(completed=240));return
    for proc in Path('/proc').glob('[0-9]*'):
        try:args=(proc/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if str(static/'worker.sh').encode() in args:
            write(ROOT/'jobs/STATIC_ALREADY_RUNNING.json',dict(pid=int(proc.name)));return
    out=static/'jobs/0/attempts'/attempt
    assert not (out/'RESUME_LAUNCH.json').exists(),'Do not submit the static continuation twice'
    # No concurrent GPU process is allowed at the handover.
    for _ in range(30):
        used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
        assert len(used)==1
        if int(used[0])<600:break
        time.sleep(10)
    else:raise RuntimeError('GPU still occupied after fork process cleanup')
    out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,TORCH_EXTENSIONS_DIR=str(ROOT.parent/'world_action_temporal_20261110_v1/cache/torch_extensions'))
    with (out/'supervisor.log').open('a') as stream:
        child=subprocess.Popen(['timeout','--signal=TERM','--kill-after=60s','45000','bash',str(static/'worker.sh'),attempt],
            cwd=static,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,attempt=attempt,static_manifest_sha256=sha(static/'MANIFEST.json'),
        fork_manifest_sha256=sha(ROOT/'MANIFEST.json'),authorization='User explicitly requested resuming interrupted local experiment',
        existing_completed_episodes=len(list((static/'runs').glob('*/*/episodes/[0-9][0-9][0-9][0-9].json'))))
    write(out/'RESUME_LAUNCH.json',receipt);write(ROOT/'jobs/STATIC_RESUMED.json',receipt)
    print('STATIC_REPLICA_RESUMED',child.pid,flush=True)
if __name__=='__main__':main()
