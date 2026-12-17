"""Read and persist the final state of the exact authorized job; no external writes."""
import os
from pathlib import Path
import json
import subprocess
from io_utils import save,sha,read

HERE=Path(__file__).resolve().parent
env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
identifier=read(HERE/'SUBMISSION_VERIFIED.json')['job_id']
assert identifier=='pt-z6sigu7w'
result=subprocess.run(['/root/.sco/bin/sco','--profile','loop','acp','jobs','describe',identifier,
    '--workspace-name','share-space-01e','--format','json'],env=env,capture_output=True,text=True,timeout=30,check=True)
job=json.loads(result.stdout)
assert job['state']=='SUCCEEDED' and job['name']==identifier
assert job['lme']['current_retries']==0
save(HERE/'JOB_COMPLETE.json',job)
print(identifier,job['state'],job['start_time'],job['complete_time'],flush=True)
