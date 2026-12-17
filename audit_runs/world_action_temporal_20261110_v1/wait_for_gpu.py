"""Wait for the sealed parent pilot and an idle local GPU; never compete."""
import os
import subprocess
import time
from common import ROOT,PARENT,read,write,sha,protocol

def main():
    start=time.monotonic()
    assert sha(PARENT/'MANIFEST.json')==protocol()['parent_manifest_sha256']
    while time.monotonic()-start<18*3600:
        parent_ready=(PARENT/'jobs/0/COMPLETE.json').exists() and (PARENT/'results/COMPLETE.json').exists()
        failure=PARENT/'jobs/0/FAILURE.json'
        if failure.exists() and not parent_ready:
            # Remain queued while the existing worker may be resuming. Never
            # treat an old failure receipt as permission to start another GPU job.
            reason='parent_incomplete_failure_receipt_present'
        else:reason='parent_incomplete'
        if parent_ready:
            for receipt_path in (PARENT/'jobs/0/COMPLETE.json',PARENT/'results/COMPLETE.json'):
                receipt=read(receipt_path)
                assert receipt['manifest_sha256']==protocol()['parent_manifest_sha256']
                for path,digest in receipt.get('files',{}).items():assert sha(path)==digest
            used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
            assert len(used)==1
            if int(used[0])<600:
                write(ROOT/'jobs/QUEUE_RELEASED.json',dict(parent_job_sha256=sha(PARENT/'jobs/0/COMPLETE.json'),
                    parent_result_sha256=sha(PARENT/'results/COMPLETE.json'),waited_s=time.monotonic()-start))
                return
            reason='waiting_for_gpu_idle'
        write(ROOT/'jobs/QUEUE_STATUS.json',dict(status=reason,parent=str(PARENT),waited_s=round(time.monotonic()-start)))
        time.sleep(30)
    raise TimeoutError('Parent/GPU not ready within18h; no GPU work started')

if __name__=='__main__':
    try:main()
    except BaseException as error:
        write(ROOT/'jobs/FAILURE.json',dict(phase='queue',error=repr(error),gpu_work_started=False))
        raise
