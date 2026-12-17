"""Run both arms in alternating task order over 24 frozen scenes with durable resume."""
from datetime import datetime,timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from analyze import report
from common import ARMS, ROOT, protocol, read, verify, write
from runner import run_arm


def main():
    verify()
    out = ROOT/"jobs"
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempt = now+"_"+uuid4().hex[:8]
    os.environ.update(SR_SHARD="bac_paired_"+attempt,ROLLOUT_ATTEMPT=attempt,CUDA_VISIBLE_DEVICES="0",NVIDIA_DRIVER_CAPABILITIES="all")
    os.environ["LD_LIBRARY_PATH"] = "/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:"+os.environ.get("LD_LIBRARY_PATH","")
    os.environ.pop("ACS_ADMISSION_ONLY",None)
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inv = subprocess.check_output(["nvidia-smi","--query-gpu=index,name,uuid,driver_version,memory.total","--format=csv,noheader"],text=True)
        assert len(inv.strip().splitlines()) == 1 and "H100" in inv
        logfile = out/"attempts"/(attempt+".log")
        logfile.parent.mkdir(exist_ok=True)
        with logfile.open("x", buffering=1) as log:
            os.dup2(log.fileno(),1)
            os.dup2(log.fileno(),2)
            print(inv, flush=True)
            subprocess.run(["bash",str(ROOT/"runtime_env.sh"),"-c","import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.backends.cudnn.version()==90701;print(torch.cuda.get_device_name(0))"],check=True)
            tasks = protocol()["tasks"]
            for visit in (1,2):
                failed = {}
                for idx,task in enumerate(tasks):
                    for arm in (ARMS if idx%2==0 else ARMS[::-1]):
                        write(out/"WORKER_STATUS.json",dict(attempt=attempt,phase="evaluating",gpu=inv.strip(),
                              task=task,arm=arm,log=str(logfile),visit=visit))
                        try:
                            assert run_arm(task,(0,1),attempt+"_"+str(visit),arm)
                        except Exception as e:
                            failed[task+"/"+arm] = repr(e)
                            print("TASK_ERROR", task, arm, repr(e),flush=True)
                if not failed:
                    break
            report()
            result=read(ROOT/"results/RESULTS.json")
            done=result["paired"] == 24 and result["complete_new"]==dict.fromkeys(ARMS,24)
            write(out/"WORKER_STATUS.json",dict(attempt=attempt,phase="complete" if done else "partial",
                  gpu=inv.strip(),log=str(logfile),errors=failed,paired=result["paired"]))
            return int(not done)


if __name__=="__main__":
    sys.exit(main())
