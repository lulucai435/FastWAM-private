"""Read-only SCO audit of historical artifacts and adopted LIBERO prefix."""
import argparse,hashlib,json,sys
from pathlib import Path
from launch_config import BASE,ROOT,OUTPUT
sys.path[:0]=[str(BASE/'recovery_v1'),str(OUTPUT/'reporting'),str(OUTPUT/'resume_artifacts_v1')]
from recovery_revision import verify_recovery
from evidence import valid_plan
from pair_evidence import canonical_pair_evidence
from traces import completed_trace

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def audit(require_pass=True):
    for name,h in json.loads((ROOT/'MANIFEST.json').read_text())['files'].items():assert sha(ROOT/name)==h,name
    recovery=verify_recovery()
    original=BASE/'attempts/libero_pipeline_v2_dual_01e/PROTECTED_BEFORE.json'
    protected=json.loads(original.read_text());issues=[];protected_bytes=0
    for name,expected in protected.items():
        p=BASE/name
        if not p.is_file():issues.append({'file':name,'reason':'missing'});continue
        protected_bytes+=p.stat().st_size
        if p.stat().st_size!=expected['bytes'] or sha(p)!=expected['sha256']:
            issues.append({'file':name,'reason':'content changed'})
        if p.stat().st_mtime_ns!=expected['mtime_ns']:
            issues.append({'file':name,'reason':'mtime changed'})
    manifest=json.loads((BASE/'EXECUTION_MANIFEST.json').read_text())
    adoption=json.loads((OUTPUT/'ADOPTION_MANIFEST.json').read_text());checked=0;record_issues=[];documented_attempts=[]
    for entry in adoption['files']:
        if entry['benchmark']!='libero':continue
        p=Path(entry['destination']);row=json.loads(p.read_text())
        try:
            assert sha(p)==entry['sha256'],'adopted content changed'
            assert 0<=row['episode_id']<20,'episode range'
            assert row['code_sha']==manifest['code_sha'] and row['protocol_sha']==manifest['protocol_sha'],'source/protocol drift'
            if 'recovery_code_sha' in row:assert row['recovery_code_sha']==recovery,'recovery drift'
            for k in ('checkpoint_sha','prototype_sha'):assert row[k]==manifest['assets']['libero'][k],k
            assert all(valid_plan(r,row['method']) for r in row['runtime']),'runtime lifecycle'
            stage=p.relative_to(OUTPUT/'runs').parts[0]
            assert canonical_pair_evidence(OUTPUT,stage,row)['verified'],'canonical pairing'
            trace_evidence=completed_trace(p)
            if trace_evidence['kind']!='exact':documented_attempts.append(trace_evidence)
        except (AssertionError,KeyError,OSError,ValueError) as exc:
            record_issues.append({'file':str(p),'reason':str(exc)})
        checked+=1
    assert checked==adoption['episodes_reused']['libero']
    result={'passed':not issues and not record_issues,'protected_files':len(protected),'protected_bytes':protected_bytes,
            'protected_manifest_sha256':sha(original),'protected_file_issues':issues,
            'adopted_libero_records_checked':checked,'record_issues':record_issues,
            'documented_attempt_segments':documented_attempts,
            'trace_registry_sha256':sha(OUTPUT/'resume_artifacts_v1/KNOWN_ATTEMPTS.json'),'recovery_code_sha':recovery,
            'manifest_sha256':sha(ROOT/'MANIFEST.json'),'no_new_rollout_or_sr':True}
    (ROOT/'INPUT_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if require_pass:assert result['passed'],'Historical evidence issues; inspect INPUT_AUDIT.json'
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--diagnose',action='store_true');args=parser.parse_args()
    audit(require_pass=not args.diagnose)
