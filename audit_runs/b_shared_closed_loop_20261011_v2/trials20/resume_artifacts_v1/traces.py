"""Immutable completed-trace evidence and bounded orphan trace archival."""
import hashlib,json,os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REQUIRED_TRACE_FIELDS={'plan','global_plan','method','layer_calls','mask_hash','selector_prepare_calls',
                       'inference_ms','action_dit_ms','selector_ms'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def verify_tools():
    check=json.loads((ROOT/'CHECKS_PASSED.json').read_text())
    assert check['passed'] and check['manifest_sha256']==sha(ROOT/'MANIFEST.json')
    for name,h in json.loads((ROOT/'MANIFEST.json').read_text())['files'].items():assert sha(ROOT/name)==h,name

def completed_trace(path,known=None):
    path=Path(path).resolve();row=json.loads(path.read_text())
    trace=path.with_suffix('.plans.jsonl');lines=[json.loads(s) for s in trace.read_text().splitlines()]
    runtime=row['runtime'];n=len(runtime)
    assert row['num_replans']==n>0,path
    assert [p['plan'] for p in runtime]==list(range(n)),path
    def matches(segment):
        return len(segment)==n and all(REQUIRED_TRACE_FIELDS<=set(t) and
            all(r.get(k)==v for k,v in t.items()) for t,r in zip(segment,runtime))
    result={'journal':str(path),'journal_sha256':sha(path),'trace_sha256':sha(trace),
            'completed_attempt_plans':n,'prior_attempt_plans':0,'kind':'exact'}
    if matches(lines):return result
    if known is None:known=json.loads((ROOT/'KNOWN_ATTEMPTS.json').read_text())['records']
    rule=known.get(str(path));assert rule is not None,('Unexplained trace mismatch',path)
    identity=[row['benchmark'],row['method'],row['suite'],str(row['task_id']),row['condition'],row['episode_id']]
    assert identity==rule['identity'],path
    assert result['journal_sha256']==rule['journal_sha256'] and result['trace_sha256']==rule['trace_sha256'],path
    prefix=rule['prior_attempt_plans']
    assert prefix>0 and n==rule['completed_attempt_plans'] and len(lines)==prefix+n,path
    assert [p['plan'] for p in lines[:prefix]]==list(range(prefix)),path
    assert matches(lines[prefix:]),path
    for segment in (lines[:prefix],lines[prefix:]):
        assert all(p['method']==row['method'] for p in segment),path
        assert [p['global_plan'] for p in segment]==list(range(segment[0]['global_plan'],segment[0]['global_plan']+len(segment))),path
    result.update(kind='documented_attempt_segments',prior_attempt_plans=prefix)
    return result

def archive_unfinished(scope,archive):
    """Call only after external confirmation that no previous writer is active.

    Every raw byte is copied and hash-verified before the unfinished source trace
    is removed. Completed episode JSON and trace files are never changed. The
    archive must be unique to an attempt and outside the searched output scope.
    """
    scope=Path(scope).resolve();archive=Path(archive).resolve()
    assert scope!=archive and scope not in archive.parents
    archive.mkdir(parents=True,exist_ok=False)
    candidates=[]
    for path in sorted(scope.rglob('*.plans.jsonl')):
        stem=path.name.removesuffix('.plans.jsonl')
        if not stem.isdigit():continue
        assert not path.is_symlink(),path
        journal=path.with_name(stem+'.json')
        if journal.exists():continue
        target=archive/path.relative_to(scope)
        candidates.append({'source':str(path),'archive':str(target),'sha256':sha(path),'bytes':path.stat().st_size})
    plan=archive/'ARCHIVE_PLAN.json'
    with plan.open('x') as f:json.dump({'scope':str(scope),'files':candidates},f,indent=2)
    for item in candidates:
        source=Path(item['source']);target=Path(item['archive'])
        assert not source.with_name(source.name.removesuffix('.plans.jsonl')+'.json').exists(),source
        target.parent.mkdir(parents=True,exist_ok=True)
        with source.open('rb') as src,target.open('xb') as dst:
            for chunk in iter(lambda:src.read(8*1024*1024),b''):dst.write(chunk)
            dst.flush();os.fsync(dst.fileno())
        assert sha(source)==sha(target)==item['sha256'],source
        source.unlink()
    with (archive/'COMPLETE.json').open('x') as f:json.dump({'archived_traces':len(candidates),'plan_sha256':sha(plan)},f)
    return candidates
