"""SCO-only full-scope reporting with scene-fix/adoption provenance gates."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OLD=ROOT.parent;BASE=OLD.parent
sys.path.insert(0,str(OLD/'reporting'))
from aggregate_scene import aggregate
from evidence import valid_plan
from pair_evidence import canonical_pair_evidence

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
METHODS=('Full','B_shared_50','B_shared_25')
AFFECTED={'dump_bin_bigbin','put_bottles_dustbin'}

def episode_paths(root,stage):
    return sorted(p for p in (root/'runs'/stage/'robotwin').rglob('*.json')
                  if p.stem.isdigit() and p.parent.name in ('demo_clean','demo_randomized'))

def validate_episode(root,stage,p,row):
    assert row['method'] in METHODS and row['benchmark']=='robotwin',p
    assert row['task_id']==row['task_name'] and row['episode_id']==int(p.stem),p
    assert row['condition']==p.parent.name and isinstance(row['success'],bool),p
    assert row['num_replans']==len(row['runtime'])>0 and row['episode_steps']>0,p
    traces=[json.loads(s) for s in p.with_suffix('.plans.jsonl').read_text().splitlines()]
    assert len(traces)==len(row['runtime']) and all(all(r.get(k)==v for k,v in t.items()) for t,r in zip(traces,row['runtime'])),('Trace mismatch',p)
    assert all(valid_plan(x,row['method']) for x in row['runtime']),p
    assert canonical_pair_evidence(root,stage,row)['verified'],p
    return row['method'],row['task_id'],row['condition'],row['episode_id']

def audit_records(root,revision,old_rows,replay_sha):
    counts={m:0 for m in METHODS};seen=set();files=set()
    for p in episode_paths(root,'standard'):
        row=json.loads(p.read_text());files.add(str(p))
        if str(p) in old_rows:
            assert sha(p)==old_rows[str(p)],('Adopted row changed',p)
        else:assert row.get('scene_fix_sha')==revision,('Missing scene-fix provenance',p)
        if 'replay_patch_sha' in row:assert row['replay_patch_sha']==replay_sha,p
        if row['task_id'] in AFFECTED and row['condition']=='demo_randomized':
            assert row.get('scene_fix_sha')==revision,('Historical affected scene included',p)
        identity=validate_episode(root,'standard',p,row)
        assert identity not in seen,('Duplicate episode',identity)
        assert 0<=row['episode_id']<20,p
        seen.add(identity);counts[row['method']]+=1
    assert set(old_rows)<=files,('Missing adopted records',sorted(set(old_rows)-files))
    return counts

def audit_smoke(root,revision):
    smoke=json.loads((root/'SCENE_SMOKE_PASSED.json').read_text())
    assert smoke['passed'] is True and smoke['manifest_sha256']==revision and smoke['real_episodes']==6
    expected={(m,t,'demo_randomized',0) for m in METHODS for t in AFFECTED};seen=set()
    for p in episode_paths(root,'fix_smoke'):
        row=json.loads(p.read_text())
        assert row['scene_fix_sha']==revision,p
        identity=validate_episode(root,'fix_smoke',p,row)
        assert identity in expected and identity not in seen,p
        seen.add(identity)
    assert seen==expected,('Missing real scene smoke episodes',expected-seen)

def audit(root=ROOT,require_smoke=True):
    revision=sha(root/'MANIFEST.json');prepared=json.loads((root/'PREPARED.json').read_text())
    assert prepared['passed'] and prepared['manifest_sha256']==revision
    assert prepared['adoption_sha256']==sha(root/'ADOPTION.json')
    fixed=json.loads((root/'MANIFEST.json').read_text())
    for name,h in fixed['files'].items():assert sha(root/name)==h,name
    for name,target in fixed['symlinks'].items():assert str((root/name).resolve())==target,name
    adopted=json.loads((root/'ADOPTION.json').read_text())
    old_rows={str(root/Path(r['file']).relative_to(OLD)):r['sha256'] for r in adopted['adopted']}
    replay_sha=sha(OLD/'replay_v2/MANIFEST.json')
    counts=audit_records(root,revision,old_rows,replay_sha)
    sys.path.insert(0,str(OLD/'resume_artifacts_v1'))
    from traces import verify_tools,completed_trace
    verify_tools();libero_traces=[]
    for stage in ('standard','libero90'):
        for p in (root/'runs'/stage/'libero').rglob('*.json'):
            if p.stem.isdigit() and p.parent.name=='standard':libero_traces.append(completed_trace(p))
    if require_smoke:audit_smoke(root,revision)
    return {'record_counts':counts,'adopted_records_checked':len(old_rows),'libero_trace_records_checked':len(libero_traces),
            'documented_libero_attempt_segments':[r for r in libero_traces if r['kind']!='exact'],
            'scene_smoke_verified':require_smoke,'manifest_sha256':revision}

def report():
    checked=audit();revision=checked['manifest_sha256']
    fixed=json.loads((ROOT/'MANIFEST.json').read_text())
    aggregate(ROOT)
    out=ROOT/'results';source=json.loads((out/'SOURCE_MANIFEST.json').read_text())
    source.update(scene_generation_revision=fixed,scene_fix_sha=revision,adoption_manifest_sha256=sha(ROOT/'ADOPTION.json'),replay_v2_manifest=json.loads((OLD/'replay_v2/MANIFEST.json').read_text()),code_sha_semantics='Frozen policy base code_sha; original recovery_code_sha for LIBERO; replay_patch_sha for reused B rows; scene_fix_sha for corrected new RoboTwin rows; adoption manifest preserves unchanged older rows.')
    source.update(resume_artifact_manifest=json.loads((OLD/'resume_artifacts_v1/MANIFEST.json').read_text()),
                  historical_trace_attempt_registry=json.loads((OLD/'resume_artifacts_v1/KNOWN_ATTEMPTS.json').read_text()))
    (out/'SOURCE_MANIFEST.json').write_text(json.dumps(source,indent=2)+'\n')
    completion=json.loads((out/'COMPLETION.json').read_text());completion['gates'].update(scene_fix_smoke=True,scene_fix_provenance=True,adopted_records_immutable=True,robotwin_trace_integrity=True,libero_trace_integrity=True)
    (out/'COMPLETION.json').write_text(json.dumps(completion,indent=2)+'\n')
    with (out/'REPORT.md').open('a') as f:
        f.write('\n\nScene-generation correction: mutable clutter bounds now reset per invocation. Old randomized data for dump_bin_bigbin and put_bottles_dustbin are excluded and regenerated for every method; old Full click_bell/randomized episode4 is excluded and replayed against its unchanged canonical scene. Original artifacts remain preserved. Per-row revision fields and the adoption manifest identify provenance. LIBERO GPU evaluation remains deferred while RoboTwin is prioritized.\n')
        f.write('\nHistorical LIBERO Full/spatial task4 episode15 retains its original21-row trace:8 rows from an unfinished attempt followed by13 rows exactly matching the completed episode journal. The byte-hashed registry identifies this sole documented exception. Outcome and latency statistics use the completed journal only; incomplete attempts do not add outcomes.\n')
    (out/'SCENE_REPORTING_MANIFEST.json').write_text(json.dumps({'scene_fix_sha':revision,'reporter_sha256':sha(__file__),'parent_reporter_sha256':sha(OLD/'reporting/aggregate.py'),'aggregate_scene_sha256':sha(Path(__file__).with_name('aggregate_scene.py'))},indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit-only',action='store_true');args=parser.parse_args()
    if args.audit_only:
        result=audit(require_smoke=False)
        (Path(__file__).parent/'RECORD_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result))
    else:report()
