"""Read-only SCO snapshot of completed episode integrity, not SR estimation."""
import hashlib,json,sys,time
from pathlib import Path
BASE=Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2');T=BASE/'trials20';OUT=T/'integrity_20261012'
sys.path.insert(0,str(T/'reporting'))
from evidence import valid_plan
from pair_evidence import canonical_pair_evidence

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
manifest=json.loads((BASE/'EXECUTION_MANIFEST.json').read_text());patch_sha=sha(T/'replay_v2/MANIFEST.json')
source_issues=[]
for name,h in manifest['files'].items():
 if sha(name)!=h:source_issues.append(name)
for name,h in json.loads((T/'replay_v2/MANIFEST.json').read_text())['files'].items():
 if sha(T/'replay_v2'/name)!=h:source_issues.append(name)
results={};details=[];seen=set();start=time.time()
for method in ['Full','B_shared_50','B_shared_25']:
 files=sorted(p for p in (T/'runs/standard/robotwin'/method).rglob('*.json') if p.stem.isdigit() and p.parent.name in ('demo_clean','demo_randomized'))
 stats={'completed_records':len(files),'passed_record_checks':0,'flagged':0}
 for p in files:
  r=json.loads(p.read_text());issues=[];identity=(method,r['task_id'],r['condition'],r['episode_id'])
  if identity in seen:issues.append('duplicate_identity')
  seen.add(identity)
  if r['method']!=method or not 0<=r['episode_id']<20:issues.append('identity_or_episode_range')
  if r['code_sha']!=manifest['code_sha'] or r['protocol_sha']!=manifest['protocol_sha']:issues.append('base_provenance')
  for key in ['checkpoint_sha','prototype_sha']:
   if r[key]!=manifest['assets']['robotwin'][key]:issues.append(key)
  if not isinstance(r['success'],bool) or r['episode_steps']<=0:issues.append('invalid_outcome')
  if r['num_replans']!=len(r['runtime']) or not r['runtime'] or not all(valid_plan(x,method) for x in r['runtime']):issues.append('runtime_or_selector_lifecycle')
  pair=canonical_pair_evidence(T,'standard',r)
  if not pair['verified']:issues.append('canonical_pairing')
  if method!='Full':
   if r.get('replay_patch_sha')!=patch_sha:issues.append('replay_provenance')
   old=BASE/'pairs/standard/robotwin'/r['task_id']/r['condition']/f"{r['episode_id']:04d}.json"
   if r.get('language_candidate_budget')!=(100 if old.exists() else 20):issues.append('language_budget')
  trace=p.with_suffix('.plans.jsonl')
  try:
   lines=[json.loads(s) for s in trace.read_text().splitlines()]
   if len(lines)!=len(r['runtime']) or any(any(row.get(k)!=v for k,v in line.items()) for line,row in zip(lines,r['runtime'])):issues.append('trace_journal_mismatch')
  except (OSError,ValueError):issues.append('missing_or_invalid_trace')
  video=Path(r.get('video_path') or '/nonexistent')
  if not video.is_file() or video.stat().st_size<=32:issues.append('missing_or_empty_video')
  else:
   with video.open('rb') as f:
    if b'ftyp' not in f.read(32):issues.append('invalid_video_header')
  stats['flagged' if issues else 'passed_record_checks']+=1
  details.append({'identity':identity,'path':str(p),'record_sha256':sha(p),'issues':issues})
 results[method]=stats
report={'started_unix':start,'finished_unix':time.time(),'source_issues':source_issues,'methods':results,'flagged_records':[r for r in details if r['issues']],
 'scope':'Source hashes; completed record identity/provenance; canonical instruction/scene metadata; recorded selector lifecycle and finite timings; trace vs journal; video exists/nonempty/MP4 header. Runtime frozen source enforces initial RGB/proprio/actor equality and finite actions.',
 'limits':'No video decoding or action re-inference. Previously concurrent Full video contents not independently proven. Live snapshot; new episodes after enumeration excluded. Passing checks is not evidence of pruning robustness or complete benchmark SR.'}
(OUT/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n');(OUT/'RECORDS.json').write_text(json.dumps(details,indent=2)+'\n');print(json.dumps(report,indent=2))
assert not source_issues,source_issues
