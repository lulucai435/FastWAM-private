"""Record CPU checks; never executes inference or submits anything."""
import os
from pathlib import Path
import subprocess
import sys
from io_utils import save,sha

HERE=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',
         PREFILL_TEST_SOURCE=str(HERE/'frozen_v1/source_v1'))
cases=[['-m','unittest','discover','-s',str(HERE.parent),'-p','test_*.py'],
       [str(HERE/'frozen_v1/test_contract.py')],
       [str(HERE/'test_batched_models.py')], [str(HERE/'test_review.py')]]
rows=[]
for args in cases:
    result=subprocess.run([sys.executable]+args,env=env,text=True,capture_output=True,timeout=120)
    rows.append(dict(command=[sys.executable]+args,returncode=result.returncode,
                     stdout=result.stdout,stderr=result.stderr))
    print(result.stdout+result.stderr,flush=True)
save(HERE/'CPU_TESTS.json',dict(passed=all(r['returncode']==0 for r in rows),runs=rows,
    source_files={str(p):sha(p) for p in list(HERE.glob('*.py'))+list(HERE.parent.glob('test_*.py'))}))
assert all(r['returncode']==0 for r in rows)
