from io_utils import ROOT,AUD,BASE,read,write,sha
assert not (ROOT/'MANIFEST.json').exists()
files={}
for r in read(ROOT/'COHORT.json')['rows']:
 for key in ['current','source97','upgrade_source']:
  if r.get(key):s=r[key];assert sha(s['path'])==s['sha256'];files[s['path']]=s['sha256']
for folder in [BASE,AUD/'rescue_signal_video_action_20261114_v1',AUD/'initial_world_classifier_20261120_v1',AUD/'world_action_temporal_20261110_v1']:
 for p in folder.glob('*.py'):files[str(p)]=sha(p)
for p in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('*.json'),BASE/'BASE_EXECUTION_MANIFEST.json',AUD/'corrected_budget_frontier_20261108_v1/run_experiment.py']:
 files[str(p)]=sha(p)
write(ROOT/'MANIFEST.json',dict(files=files,states=120,new_rollouts=0))
print('SEALED',len(files),sha(ROOT/'MANIFEST.json'))
