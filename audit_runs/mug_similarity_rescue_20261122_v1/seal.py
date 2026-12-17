from common import ROOT,BASE,read,write,sha,source_control
assert not (ROOT/'MANIFEST.json').exists()
files={}
for c in read(ROOT/'CASES.json')['tasks']['hanging_mug']:
 source_control(c)
 for key in ['source_control','source_global50']:
  s=c[key];assert sha(s['path'])==s['sha256'];files[s['path']]=s['sha256']
 files[c['pair_path']]=sha(c['pair_path'])
for p in [*ROOT.glob('*.py'),*ROOT.glob('*.sh'),*ROOT.glob('*.json'),* (ROOT/'robotwin_root/script').glob('*.py')]:files[str(p)]=sha(p)
for dirname in ['action_residual_acs_20261019_v1','world_action_temporal_20261110_v1','world_action_value_probe_20261108_v2','dynamic_budget_value_20261103_v1','global_dynamic_cache_20261025_v1','world_read_diagnostic_20261020_v1','video_refresh_20261021_v1']:
 for p in (ROOT.parent/dirname).glob('*.py'):files[str(p)]=sha(p)
for p in [(ROOT/'robotwin_root/policy/fastwam_policy/deploy_policy.py').resolve(),ROOT.parent/'corrected_budget_frontier_20261108_v1/run_experiment.py',BASE/'BASE_EXECUTION_MANIFEST.json']:
 files[str(p)]=sha(p)
write(ROOT/'MANIFEST.json',dict(files=files,selection_is_derived_from_frozen_rule=True,maximum_rollouts=24))
print('SEALED',len(files),sha(ROOT/'MANIFEST.json'))
