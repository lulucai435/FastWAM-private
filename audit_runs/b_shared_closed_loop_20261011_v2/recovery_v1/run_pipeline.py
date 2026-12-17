"""Pass real controls and resume audit, then run every prespecified method/task."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from ab_runtime import ROOT, atomic_json, file_hash
from recovery_revision import verify_recovery
from verify_resume import verify

sys.path.insert(0, str(ROOT/'reporting'))
from evidence import preflight_evidence, smoke_evidence, resume_evidence


def pipeline(bench, attempt):
    assert bench == 'libero'
    verify_recovery()
    manifest=json.loads((ROOT/'EXECUTION_MANIFEST.json').read_text())
    for path,sha in manifest['files'].items():assert file_hash(path)==sha,path
    control=ROOT/f'runs/smoke/{bench}/preflight/PREFLIGHT_PASSED.json'
    command=lambda stage:[sys.executable,str(ROOT/'recovery_v1/run_stage.py'),bench,stage,attempt]
    if not (preflight_evidence(control,bench,manifest) and smoke_evidence(ROOT,bench,manifest)):
        subprocess.run(command('smoke'),check=True)
    assert preflight_evidence(control,bench,manifest), 'Real preflight evidence incomplete'
    assert smoke_evidence(ROOT,bench,manifest), 'Real environment smoke evidence incomplete'
    if not resume_evidence(ROOT,bench,manifest):
        marker=ROOT/f'RESUME_VERIFIED_{bench}.json'
        assert not marker.exists(), 'Existing resume evidence is invalid; investigate before proceeding'
        evidence=ROOT/'verification'/bench/f'{attempt}_resume.json'
        verify(ROOT,bench,command('smoke'),evidence)
        atomic_json(marker,{'code_sha':manifest['code_sha'],'evidence':str(evidence.relative_to(ROOT)),
                            'sha256':file_hash(evidence)})
    assert resume_evidence(ROOT,bench,manifest)
    # Budgets are fixed, regardless of smoke or rollout success rate.
    for stage in (['standard','libero90'] if bench=='libero' else ['standard']):
        complete=ROOT/f'runs/{stage}/{bench}/STAGE_COMPLETE.json'
        if complete.exists():
            assert json.loads(complete.read_text())['code_sha']==manifest['code_sha']
            continue
        subprocess.run(command(stage),check=True)
    atomic_json(ROOT/f'PIPELINE_FINISHED_{bench}.json',{'benchmark':bench,'code_sha':manifest['code_sha']})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('benchmark',choices=['libero','robotwin']);parser.add_argument('attempt')
    args=parser.parse_args();pipeline(args.benchmark,args.attempt)
