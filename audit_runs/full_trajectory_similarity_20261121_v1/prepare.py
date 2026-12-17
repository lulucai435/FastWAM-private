import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;AUD=ROOT.parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cal=read(AUD/'action_residual_acs_20261019_v1/INPUTS.json')['states']
eps={r['episode_index']:r for r in cal if r['episode_rank']==0 and r['rollout_phase']=='early'}
seqpath=AUD/'global_dynamic_cache_20261025_v1/jobs/development/inputs/INPUTS.json'
seq=read(seqpath);rows=[]
for eid,r in eps.items():
 ss=sorted([s for s in seq if s['episode_index']==eid],key=lambda s:s['frame_index'])
 assert [s['frame_index'] for s in ss]==list(range(0,r['episode_length'],8))
 for s in ss:
  assert sha(s['file'])==s['observation_sha256']
  rows.append(dict(s,task_index=r['task_index'],plan_index=s['sequence_index']+1,plans_in_episode=len(ss),episode_length=r['episode_length']))
assert len(rows)==457
(ROOT/'COHORT.json').write_text(json.dumps(dict(states=rows,source=str(seqpath),source_sha256=sha(seqpath)),indent=2)+'\n')
bank=read(AUD/'corrected_budget_frontier_20261108_v1/SCHEDULES.json')
(ROOT/'SCHEDULES.json').write_text(json.dumps(dict(arms=[r for r in bank['arms'] if r['name'] in ['terminal_plain_b97','global50']]),indent=2)+'\n')
protocol=dict(states=457,episodes=12,source='Same12 calibration dataset episodes, every8 frames from frame0 to last available input; not simulated closed-loop execution',noise='torch.randn((1,32,14),CPU generator seed42), identical for all states and budgets',budget_masks='Frozen original terminal97 andglobal50/165',metrics=['full-path residual cosine30x10x10','schedule score97/165','first8 action RMSE versus eagerFull','firstplan score rank within each trajectory','firstplan versus laterplans, task-equal aggregate'],interpretation='Offline data trajectories, not the rescued SR canonical scenes. Similarity computation requiresFull and is diagnostic, not free online gate.',existing_calibration_noise='Prior36 calibration states used different stored seeds; this scan fixes noise to isolate observation differences')
(ROOT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
env=(AUD/'initial_world_classifier_20261120_v1/runtime_env.sh').read_text().replace(str(AUD/'initial_world_classifier_20261120_v1'),str(ROOT));(ROOT/'runtime_env.sh').write_text(env)
print('prepared',len(rows))
