"""Freeze already completed rollouts from both sources; reuse exact old states."""
import importlib.util
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parent
DISCOVERY=ROOT.parent/'rescue_signal_20261112_v1'
sys.path.insert(0,str(DISCOVERY))
from rescue_common import read,write,sha


def main():
    assert not (ROOT/'SNAPSHOT.json').exists()
    sources=['low97_rescue_20261112_v2','rescue_signal_guards_20261112_v1']
    snapshots=[];states={};labels={};windows=[];pins={}
    for name in sources:
        src=ROOT.parent/name;dest=ROOT/'snapshots'/name;dest.mkdir(parents=True)
        spec=importlib.util.spec_from_file_location('_build_'+name,DISCOVERY/'build_dataset.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.ROOT=dest;module.SOURCE=src;module.main()
        snap=read(dest/'SNAPSHOT.json');snapshots.append(dict(source=name,rollouts=snap['completed_rollouts'],states=snap['states']))
        for k,h in snap['files'].items():
            assert k not in pins or pins[k]==h
            pins[k]=h
        for row in read(dest/'STATES.json')['rows']:
            assert row['state_id'] not in states
            states[row['state_id']]=row
        data=read(dest/'LABELS.json');windows.extend(data['window_rows'])
        for row in data['rows']:labels[row['state_id']]=row
    assert states.keys()==labels.keys()
    write(ROOT/'STATES.json',dict(rows=list(states.values()),feature_boundary='Current observation and executed history, common33 prefix; not current completed97/165 action'))
    write(ROOT/'LABELS.json',dict(rows=list(labels.values()),window_rows=windows,
          target='Single differing plan budget, identical causal past and decision observation, same other nominal budgets'))
    old=read(DISCOVERY/'STATES.json')['rows'];reused=[]
    for row in old:
        key=row['state_id']
        assert states[key]==row,key
        origin=DISCOVERY/'features'/key;receipt=read(origin/'COMPLETE.json')
        assert sha(origin/'FEATURES.npz')==receipt['features_sha256']
        assert receipt['snapshot_sha256']==sha(DISCOVERY/'SNAPSHOT.json')
        shutil.copytree(origin,ROOT/'features'/key)
        reused.append(dict(state_id=key,origin=str(origin),receipt_sha256=sha(origin/'COMPLETE.json')))
    rows=list(labels.values());old_ids={r['state_id'] for r in old}
    fresh=[r for r in rows if r['state_id'] not in old_ids]
    write(ROOT/'SNAPSHOT.json',dict(states=len(states),completed_rollouts=sum(s['rollouts'] for s in snapshots),
          sources=snapshots,files=pins,groups=sorted({r['group'] for r in rows}),
          positive=sum(r['delta_sr']>0 for r in rows),ties=sum(r['delta_sr']==0 for r in rows),harmful=sum(r['delta_sr']<0 for r in rows),
          new_states=len(fresh),new_positive=sum(r['delta_sr']>0 for r in fresh),new_harmful=sum(r['delta_sr']<0 for r in fresh),
          reused_features=reused,discovery_snapshot_sha256=sha(DISCOVERY/'SNAPSHOT.json'),
          frozen_rules_sha256=sha(DISCOVERY/'FROZEN_RULES.json'),snapshot_unix=time.time(),
          retrospective=True,independent_rollout_sr=False))
    for name in ['rescue_common.py','collect_features.py','explore_candidates.py','analyze.py','SPEC.json']:
        shutil.copy2(DISCOVERY/name,ROOT/name)
    # No current model outputs or new labels are used to revise the rule bank.
    write(ROOT/'VALIDATION_SPEC.json',dict(rules=str(DISCOVERY/'FROZEN_RULES.json'),
          frozen_rules_sha256=sha(DISCOVERY/'FROZEN_RULES.json'),primary_world='world_over_revision_top3',
          primary_nonworld='inverse_revision_top3',no_refit=True,
          discovery_states_excluded_from_confirmation=True,first_plan='abstain: history absent',
          source_count=len(sources),consolidated_model_load=True))
    print('COMBINED_SNAPSHOT',len(states),'states',len(fresh),'new',len(reused),'reused',flush=True)


if __name__=='__main__':main()
