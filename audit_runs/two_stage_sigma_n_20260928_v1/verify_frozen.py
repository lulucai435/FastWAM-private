"""CPU-only checks of the exact authorized frozen payload."""
import os
from pathlib import Path
import subprocess
from io_utils import read, save, sha, validate_plan

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / 'frozen_v1'
REPO = ROOT.parent.parent


def main():
    plan = validate_plan(FROZEN / 'RUN_PLAN.json')
    assert plan['gpu_authorized'] and plan['authorization_quote'] == '授权提交'
    assert sha(FROZEN / 'RUN_PLAN.json') == read(ROOT / 'FROZEN_RECORD.json')['plan_sha256']
    env = dict(os.environ, TWO_STAGE_SOURCE=str(FROZEN / 'source_v1'),
               PRIOR_COMPUTE_TEST_SOURCE=str(FROZEN / 'source_v1'),
               PRIOR_COMPUTE_TEST_PARENT=str(ROOT.parent / 'one_pass_future_kv_20260924_v1/source_v1'),
               PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    python = str(REPO / '.venv/bin/python')
    commands = [
        [python, '-m', 'unittest', 'discover', '-s', str(FROZEN), '-p', 'test_*.py'],
        [python, str(ROOT.parent / 'prior_guided_compute_20260927_v1/frozen_v1/test_model_prior.py')],
        ['bash', '-n', str(FROZEN / 'run_a.sh')],
    ]
    results = []
    for command in commands:
        result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=120)
        results.append(dict(command=command, returncode=result.returncode,
                            stdout=result.stdout, stderr=result.stderr))
        print(result.stdout, result.stderr, flush=True)
        assert result.returncode == 0, command
    save(ROOT / 'FROZEN_CPU_TESTS.json', dict(passed=True, cpu_only=True,
         plan_sha256=sha(FROZEN / 'RUN_PLAN.json'), results=results))


if __name__ == '__main__':
    main()
