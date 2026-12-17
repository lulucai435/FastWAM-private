"""Read-only status collection for the single authorized attempt; never resubmits."""
import json
import os
from pathlib import Path
import subprocess
import argparse

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--submission', type=Path, default=root / 'submission.json')
args = parser.parse_args()
root = args.submission.resolve().parent
submission = json.loads(args.submission.read_text())
environment = {k: v for k, v in os.environ.items()
               if k not in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy')}
command = ['/root/.sco/bin/sco', '--profile', 'loop', 'acp', 'jobs', 'describe', submission['job_id'],
           '--workspace-name', 'share-space-01e', '--format', 'json']
job = json.loads(subprocess.check_output(command, env=environment, text=True, timeout=30))
assert job['name'] == submission['job_id'] and job['ownership']['user_name'] == 'L202500128'
assert job['resource_pool']['name'] == submission['pool']
assert job['scheduling']['quota_type'] == 'SPOT'
assert job['lme']['max_retries'] == job['lme']['current_retries'] == 0
assert not job['lme']['enable_checker'] and not job['lme']['enable_health_monitor']
role = job['roles'][0]
assert len(job['roles']) == 1 and role['total_replicas'] == 1
assert role['startup_script'] == submission['command']
assert role['resource_spec'][0]['name'] == submission['worker_spec']
assert role['resource_spec'][0]['limits']['nvidia.com/gpu'] == '1'
assert len(job['mount']) == 1
mount = job['mount'][0]
assert (mount['type'], mount['id'], mount['subdir'], mount['mount_path'], mount['zone']) == (
    'PV_AFS', '01995896-d54c-7816-90b3-0ce73bce9936', '/L202500128', '/data', 'cn-sh-01e')
(root / 'JOB_STATUS.json').write_text(json.dumps(job, indent=2) + '\n')
result = {k: job.get(k) for k in ('name', 'state', 'create_time', 'start_time', 'finish_time', 'update_time')}
output = Path(submission['output'])
if (output / 'runtime.json').exists():
    runtime = json.loads((output / 'runtime.json').read_text())
    result['runtime'] = {k: runtime.get(k) for k in ('gpu', 'torch', 'cuda', 'compiled_graphs_after_warmup', 'baseline_replay_sha256')}
if (output / 'PROGRESS.json').exists():
    episodes = json.loads((output / 'PROGRESS.json').read_text())['episodes']
    result['episodes_completed'] = len(episodes)
    result['last_episode'] = episodes[-1] if episodes else None
print(json.dumps(result, indent=2))
