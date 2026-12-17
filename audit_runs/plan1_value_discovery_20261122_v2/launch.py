import os,subprocess,fcntl,sys
from io_utils import ROOT,read,write,sha,verify
attempt=sys.argv[1];assert attempt and all(c.isalnum() or c in '_-' for c in attempt)
verify()
assert not (ROOT/'results/COMPLETE.json').exists()
with (ROOT/'jobs/launch.lock').open('w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for f in (ROOT/'jobs').glob('*/LAUNCH.json'):
  r=read(f)
  try:cmd=(__import__('pathlib').Path('/proc')/str(r['pid'])/'cmdline').read_bytes()
  except FileNotFoundError:continue
  assert str(ROOT/'worker.sh').encode() not in cmd,'Already running'
 out=ROOT/'jobs'/attempt;out.mkdir()
 with (out/'supervisor.log').open('w') as f:
  child=subprocess.Popen(['bash',str(ROOT/'worker.sh'),attempt],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
 write(out/'LAUNCH.json',dict(pid=child.pid,attempt=attempt,manifest_sha256=sha(ROOT/'MANIFEST.json')))
 print('STARTED',child.pid,out)
