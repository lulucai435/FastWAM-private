"""Submit the explicitly authorized one-GPU attempt once, then verify resolution."""
import os
from pathlib import Path
import re
import subprocess

from io_utils import read, save, sha, validate_plan

ROOT = Path(__file__).resolve().parent
NAME = 'fastwam-two-stage-sigma-a-0928-v1'
WORKSPACE = 'share-space-01e'
IMAGE = 'registry.cn-sh-01.sensecore.cn/ccr-zhicheng-01/llc-dyvla-v2:dynamic-vla-20260829175506'
VOLUME = '01995896-d54c-7816-90b3-0ce73bce9936'
COMMAND = f'bash {ROOT}/frozen_v1/run_a.sh'


def main():
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    base = ['/root/.sco/bin/sco', '--profile', 'loop', 'acp', 'jobs']

    def sco(args):
        result = subprocess.run(base + args, env=env, text=True, capture_output=True, timeout=120)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return result.stdout

    assert not (ROOT / 'SUBMIT_ATTEMPT.json').exists(), 'One attempt only; do not auto-resubmit'
    plan = validate_plan(ROOT / 'frozen_v1/RUN_PLAN.json')
    assert plan['gpu_authorized'] and plan['authorization_quote'] == '授权提交'
    assert sha(ROOT / 'frozen_v1/RUN_PLAN.json') == read(ROOT / 'FROZEN_RECORD.json')['plan_sha256']
    tests = read(ROOT / 'FROZEN_CPU_TESTS.json')
    assert tests['passed'] and tests['plan_sha256'] == sha(ROOT / 'frozen_v1/RUN_PLAN.json')
    assert not Path(plan['output']).exists()
    assert not Path(plan['output'] + '.worker.log').exists()
    existing = sco(['list', '--workspace-name', WORKSPACE, '--display-name', 'fastwam-two-stage-sigma-a-0928',
                    '--page-size', '100', '--format', 'json'])
    assert existing.strip() == 'No jobs found', existing
    args = ['create', '--workspace-name', WORKSPACE, '--aec2-name', 'computing-cluster-01e',
        '--job-name', NAME, '--container-image-url', IMAGE, '--training-framework', 'pytorch',
        '--worker-spec', 'N6lS.Iu.I10.1', '--worker-nodes', '1', '--priority', 'NORMAL',
        '--quota-type', 'spot', '--retry-times=0', '--enable-fault-tolerance=false',
        '--enable-anomaly-detection=false', '--storage-mount',
        f'{VOLUME}/L202500128:/data,{VOLUME}/share-folder:/share', '--command', COMMAND]
    save(ROOT / 'SUBMIT_ATTEMPT.json', dict(display_name=NAME, command=base+args,
        plan_sha256=sha(ROOT / 'frozen_v1/RUN_PLAN.json'), authorized=True))
    output = sco(args)
    (ROOT / 'SUBMIT_OUTPUT.log').write_text(output)
    identifiers = set(re.findall(r'\bpt-[a-z0-9]+\b', output))
    assert len(identifiers) == 1, output
    identifier = identifiers.pop()
    raw = sco(['describe', identifier, '--workspace-name', WORKSPACE, '--format', 'json'])
    (ROOT / 'JOB_SUBMITTED.json').write_text(raw)
    resolved = read(ROOT / 'JOB_SUBMITTED.json')
    assert resolved['name'] == identifier and resolved['display_name'] == NAME
    assert resolved['workspace_name'] == WORKSPACE
    assert resolved['ownership']['user_name'] == 'L202500128'
    assert resolved['resource_pool']['name'] == 'computing-cluster-01e'
    assert resolved['scheduling']['quota_type'] == 'SPOT' and resolved['scheduling']['priority'] == 'NORMAL'
    assert resolved['fault_tolerance']['backoff_limit'] == 0 and resolved['lme']['max_retries'] == 0
    role, = resolved['roles']
    assert role['total_replicas'] == 1 and role['startup_script'] == COMMAND and role['image_path'] == IMAGE
    spec, = role['resource_spec']
    assert spec['name'] == 'N6lS.Iu.I10.1' and spec['requests']['nvidia.com/gpu'] == '1'
    assert len(resolved['mount']) == 2
    mounts = {m['mount_path']: m for m in resolved['mount']}
    for path, subdir in [('/data', '/L202500128'), ('/share', '/share-folder')]:
        m = mounts[path]
        assert m['type'] == 'PV_AFS' and m['id'] == VOLUME and m['subdir'] == subdir and m['zone'] == 'cn-sh-01e'
    save(ROOT / 'SUBMISSION_VERIFIED.json', dict(job_id=identifier, state=resolved['state'],
        resources_and_mounts_verified=True, expected_action_nfe=77230, worker_timeout_seconds=7200))
    print(identifier, resolved['state'], 'RESOURCE_AND_MOUNT_VERIFICATION_PASSED', flush=True)


if __name__ == '__main__':
    main()
