"""Snapshot all completed intervention pairs for exploratory signal discovery."""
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
    states=[];labels=[];windows=[];pins={};sources=[]
    for name in ['low97_rescue_20261112_v2','rescue_signal_guards_20261112_v1']:
        src=ROOT.parent/name;dest=ROOT/'snapshots'/name;dest.mkdir(parents=True)
        spec=importlib.util.spec_from_file_location('_build_'+name,DISCOVERY/'build_dataset.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        mod.ROOT=dest;mod.SOURCE=src;mod.main()
        snap=read(dest/'SNAPSHOT.json');pins.update(snap['files'])
        sources.append(dict(source=name,completed_rollouts=snap['completed_rollouts']))
        states.extend(read(dest/'STATES.json')['rows'])
        data=read(dest/'LABELS.json');labels.extend(data['rows']);windows.extend(data['window_rows'])
    assert len({r['state_id'] for r in states})==len(states)==len(labels)
    write(ROOT/'STATES.json',dict(rows=states,feature_boundary='Current observation and past executed plan; no completed current candidate output'))
    write(ROOT/'LABELS.json',dict(rows=labels,window_rows=windows,target='Observed single-plan97->165 final success difference'))
    write(ROOT/'SNAPSHOT.json',dict(states=len(states),sources=sources,files=pins,
          positive=sum(r['delta_sr']>0 for r in labels),harmful=sum(r['delta_sr']<0 for r in labels),ties=sum(r['delta_sr']==0 for r in labels),
          groups=sorted({r['group'] for r in labels}),created_unix=time.time(),
          mode='Exploratory: all current labels may inform candidate design; no independent validation claim'))
    for name in ['rescue_common.py']:
        shutil.copy2(DISCOVERY/name,ROOT/name)
    shutil.copy2(DISCOVERY/'collect_features.py',ROOT/'legacy_features.py')
    shutil.copy2(ROOT.parent/'low97_rescue_20261112_v2/SCHEDULES.json',ROOT/'SCHEDULES.json')
    write(ROOT/'PROTOCOL.json',dict(objective='Iterative search for budget-specific world-action signals',
          online_candidates=['prefix_fresh_minus_cached_residual','world_alignment_and_localization','schedule_specific_cache_age_exposure'],
          diagnostic_only='Completed97/165 actions may be used only after FEATURES are saved, in separate DIAGNOSTIC files',
          compute='One short offline replay batch on all paired states; no new simulator rollouts',
          labels='Use rescue/harm/tie to design new candidates; avoid repeated large-scale confirmation of weak proxies',
          positive_and_harmful_costs='Report separately; shared trajectories do not make independent samples',
          n_states=len(states),max_gpu_seconds=1800))
    print('SEARCH_SNAPSHOT',len(states),'positive',sum(r['delta_sr']>0 for r in labels),'harmful',sum(r['delta_sr']<0 for r in labels))


if __name__=='__main__':main()
