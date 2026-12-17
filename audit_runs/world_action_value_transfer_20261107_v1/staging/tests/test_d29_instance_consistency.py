import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/libero'))
audit = importlib.import_module('audit_d29_instance_consistency')
verify = importlib.import_module('verify_d29_instance_consistency')


def test_independent_statistics_ties_and_undefined():
    a=[3,1,1,2];b=[1,2,2,4]
    assert np.isclose(audit.rho(a,b),verify.rho(a,b))
    assert audit.rho([1,1],[2,3]) is None
    assert verify.rho([1,1],[2,3]) is None
    values=[1,3,8,10,10]
    actual=audit.distribution(values,'n_');expected=verify.distribution(values,'n_')
    for key,value in actual.items():assert np.isclose(value,expected[key])


def test_grouped_calibration_only_and_freeze(tmp_path,monkeypatch):
    rows=[]
    for suite_index,suite in enumerate(audit.SUITES):
        for task in range(3):
            for instance in range(3):
                for chunk in range(2):
                    rows.append(dict(state_id=f'{suite}-{task}-{instance}-{chunk}',suite=suite,task_id=task,
                                     episode_id=instance,chunk=chunk,score=.1+len(rows)/1000,nstar=3+(task+chunk)%5))
    original=audit.fit_table; calls=[]
    def checked(scores,labels,*args):
        held=len(calls)
        cal=[r for r in rows if r['episode_id']!=held]
        assert scores==[r['score'] for r in cal]
        assert labels==[r['nstar'] for r in cal]
        calls.append(held)
        return original(scores,labels,*args)
    monkeypatch.setattr(audit,'fit_table',checked)
    tables,predictions=audit.build_frozen(rows,tmp_path)
    assert calls==[0,1,2] and len(predictions)==len(rows)
    assert len({r['state_id'] for r in predictions})==len(rows)
    assert all('nstar' not in r for r in predictions)
    splits=json.loads((tmp_path/'splits.json').read_text())['folds']
    assert sum(len(s['heldout_episodes']) for s in splits)==36
    for i,split in enumerate(splits):
        assert all(ep[2]==i for ep in split['heldout_episodes'])
        assert all(ep[2]!=i for ep in split['calibration_episodes'])
        assert tables[f'I{i}']==verify.independent_table([r for r in rows if r['episode_id']!=i],10)
    assert not (tmp_path/'full_reference_mapping.json').exists()


def test_independent_metrics_histogram_and_difference():
    rows=[dict(suite='s',task_id=0,episode_id=i,score=s,nhat=n,nstar=y) for i,s,n,y in
          [(0,.1,3,4),(1,.2,6,3),(2,.3,8,8)]]
    verify.check(audit.allocation_metrics(rows),verify.metrics(rows))
    result=audit.allocation_metrics(rows)
    assert sum(result[f'nhat_count_{n}'] for n in range(1,11))==3
    assert sum(result[f'difference_count_{n}'] for n in range(-9,10))==3
