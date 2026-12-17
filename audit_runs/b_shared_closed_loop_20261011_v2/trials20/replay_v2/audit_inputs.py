"""SCO-only real canonical metadata and overlapping-writer trace audit."""
import json,hashlib
from pathlib import Path
from replay_language import description_budget
ROOT=Path(__file__).resolve().parent;T=ROOT.parent
m=ROOT/'MANIFEST.json'
for name,h in json.loads(m.read_text())['files'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
budgets={20:0,100:0}
for p in (T/'pairs/standard/robotwin').rglob('*.json'):
    if not p.stem.isdigit() or p.parent.name not in ('demo_clean','demo_randomized') or int(p.stem)>=20:continue
    row=json.loads(p.read_text());budgets[description_budget(p.parent.parent.name,p.parent.name,int(p.stem),row)]+=1
assert budgets[100]>0
issues=[];checked=0
for p in (T/'runs/standard/robotwin/Full').rglob('*.json'):
    if not p.stem.isdigit() or p.parent.name not in ('demo_clean','demo_randomized'):continue
    row=json.loads(p.read_text());trace=p.with_suffix('.plans.jsonl');checked+=1
    lines=[json.loads(s) for s in trace.read_text().splitlines()] if trace.exists() else []
    if len(lines)!=len(row['runtime']) or any(any(r.get(k)!=v for k,v in t.items()) for t,r in zip(lines,row['runtime'])):issues.append({'record':str(p),'trace_rows':len(lines),'journal_rows':len(row['runtime'])})
(T/'replay_v2/FULL_TRACE_AUDIT.json').write_text(json.dumps({'checked':checked,'issues':issues,'note':'Live snapshot. Flags mismatch only; does not validate video integrity.'},indent=2)+'\n')
result={'passed':True,'unit_checks':4,'real_canonical_budgets':budgets,'full_trace_mismatches':len(issues),'manifest_sha256':hashlib.sha256(m.read_bytes()).hexdigest()}
(ROOT/'CHECKS_PASSED.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
