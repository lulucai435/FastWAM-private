"""Seal a new experiment before submission; never rewrite a running experiment."""
import ast
from pathlib import Path
from protocol import ROOT, dump, read, sha, validate_splits, verify_code


def main():
    assert not (ROOT/'attempts').exists(), 'Do not reseal an experiment with attempts'
    assert not (ROOT/'submission.json').exists(), 'Do not reseal a submitted experiment'
    groups=validate_splits()
    dump(ROOT/'SPLITS.json',{k:[dict(id=s['id'],task_index=s['task_index'],
        episode_index=s['episode_index'],phase=s['rollout_phase'],
        input_sha256=s['observation_sha256']) for s in v] for k,v in groups.items()})
    for p in ROOT.glob('*.py'):
        ast.parse(p.read_text(),filename=str(p))
    files=sorted([p.name for p in ROOT.glob('*.py')]+[
        'README.md','worker.sh','submit.sh','submission_plan.json','SPLITS.json',
        'INPUTS.json','BASE_EXECUTION_MANIFEST.json','source_manifest.json','skip_schedule.json'])
    dump(ROOT/'experiment_manifest.json',dict(protocol='whole-block-residual-acs-v1',
        files={name:sha(ROOT/name) for name in files}))
    verify_code()
    print('SEALED',len(files),'experiment files;',len(read(ROOT/'source_manifest.json')['files']),
        'source files; 108 input hashes verified')


if __name__=='__main__': main()
