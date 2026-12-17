from common import ROOT,read,write,sha,cases,load_baseline,load_reused
OLD=ROOT.parent/'mug_similarity_rescue_20261122_v1'
assert not (ROOT/'MANIFEST.json').exists()
files=dict(read(OLD/'MANIFEST.json')['files'])
for p,h in files.items():assert sha(p)==h,p
for c in cases('hanging_mug'):
 load_baseline(c)
 for key in ['source_baseline','source_intervention']:
  if key in c:
   source=c[key];assert sha(source['path'])==source['sha256'];files[source['path']]=source['sha256']
 if c['execution']=='reused':load_reused(c)
 files[c['pair_path']]=sha(c['pair_path'])
for p in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('*.json'),*(ROOT/'robotwin_root/script').glob('*.py'),OLD/'scan/ALL_PLANS.json',OLD/'SELECTION.json',OLD/'jobs/COMPLETE.json']:
 files[str(p)]=sha(p)
write(ROOT/'MANIFEST.json',dict(files=files,new_rollouts=23,reused_rollouts=1,windows_fixed_before_new_outcomes=True))
print('SEALED',len(files),sha(ROOT/'MANIFEST.json'))
