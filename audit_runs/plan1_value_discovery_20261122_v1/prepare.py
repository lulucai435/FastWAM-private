from io_utils import ROOT,AUD,read,write,sha
import shutil
assert not (ROOT/'MANIFEST.json').exists()
old=AUD/'initial_world_classifier_20261120_v1'
latest=read(AUD/'first_plan_full120_20261120_v1/results/RESULTS.json')
labels={r['scene_key']:r for r in latest['rows']};assert len(labels)==18
rows=[]
for c in read(old/'CASES.json')['rows']:
 if c['cohort']!='original120':continue
 c=dict(c)
 if c['low97_success']:group='sufficient97';upgrade=None;src=None
 else:
  r=labels[c['scene_key']];group='rescued' if r['success'] else 'not_rescued';upgrade=r['success'];src=dict(path=r['episode_path'],sha256=r['episode_sha256'])
 c.update(group=group,target=int(group=='rescued'),first_upgrade_success=upgrade,upgrade_source=src)
 c.pop('label',None);c.pop('label_category',None)
 assert sha(c['current']['path'])==c['current']['sha256']
 rows.append(c)
assert len(rows)==120 and len({r['scene_key'] for r in rows})==120
assert {g:sum(r['group']==g for r in rows) for g in ['rescued','not_rescued','sufficient97']}==dict(rescued=7,not_rescued=11,sufficient97=102)
write(ROOT/'COHORT.json',dict(rows=rows,updated_labels_from=str(AUD/'first_plan_full120_20261120_v1/results/RESULTS.json'),label_sha256=sha(AUD/'first_plan_full120_20261120_v1/results/RESULTS.json')))
shutil.copy2(AUD/'mug_fixed_p12_14_20261122_v1/SCHEDULES.json',ROOT/'SCHEDULES.json')
env=(old/'runtime_env.sh').read_text().replace(str(old),str(ROOT));(ROOT/'runtime_env.sh').write_text(env)
write(ROOT/'PROTOCOL.json',dict(purpose='Discover initial-plan signals of upgrade value on original120 scenes',groups=dict(rescued=7,not_rescued=11,sufficient97=102),
 action_policy='Frozen97/165; original Full300 diagnostic; current initial inputs and seed42',
 early_features=['native firststep world/action attention:30 action blocks, extra readout math','firststep velocity/action estimate:30 blocks','residual change at step2 first3layers:33 blocks'],
 diagnostic_features=['all30x10x10 Full-path cosine tables','fresh vs reused residual relative error under97mask','same-state97/165 actions vsFull','low97 first8action and late attention patterns'],
 causal_limits='Full residual tables and completed candidate differences are expensive diagnostics. Early action estimates are provisional normalized model-space predictions. Attention is a latent image-read pattern, not verified object pose/contact geometry.',
 evaluate=['all120:7rescue vs113not-selected-benefit','failed18:7rescue vs11unrescued','positive-task40:7rescue vs33others'],
 validation=['leave-one-scene-out','leave-one-task-out'],models=['task_only','fixed PCA4 class-balanced L2 logistic for each family','task_plus_family logistic','train-only best scalar screening for early and diagnostic families','train-only PCA4 kmeans3 cluster gate on world_action'],
 selection='Report all fixed families; global scalar rankings descriptive only; screen scalar and determine orientation only within training fold; no tuning on held-out labels',
 outcomes='Classification and mechanism diagnostics only; no new simulator SR.102 successes have unknown first-upgrade outcomes, cannot estimate harm or deployedSR.',
 exclusions='No additional3 rescue scenes mixed into this primary cohort. No future rollout states enter features.'))
for d in ['jobs','features','results','cache']:(ROOT/d).mkdir(exist_ok=True)
print('COHORT_READY',len(rows))
