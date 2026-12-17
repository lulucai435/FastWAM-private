"""Create a new immutable audit bundle; refuses existing output or bundle."""
import hashlib
import json
from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
repo = root.parents[1]
target = root/'frozen_v1'
assert not target.exists()
assert not Path('/data/ckpt/FastWAM/audits/20260923_video_kv_reuse_v1').exists()
files = [root/n for n in ('run.sh', 'PLANNED_SUBMISSION.json', 'PROTOCOL.md',
                          'INTERPRETATION_AUTHORIZATION.md', 'DATASET_AUDIT.json', 'final_cpu_tests.xml')]
files += [repo/'experiments/libero'/n for n in ('video_kv_reuse_audit.py', 'video_kv_reuse_runtime.py',
                                               'run_video_kv_reuse_audit.py', 'analyze_video_kv_reuse_audit.py')]
files += [repo/'tests'/n for n in ('test_video_kv_reuse_audit.py', 'test_analyze_video_kv_reuse_audit.py',
                                 'test_run_video_kv_reuse_audit.py')]
assert all(p.is_file() for p in files)
target.mkdir()
for source in files:
    shutil.copy2(source, target/source.name)
entries = [dict(path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(target.iterdir())]
manifest = dict(files=entries, sha256=hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest())
(target/'MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps(dict(snapshot=str(target), files=len(entries), sha256=manifest['sha256'])))
