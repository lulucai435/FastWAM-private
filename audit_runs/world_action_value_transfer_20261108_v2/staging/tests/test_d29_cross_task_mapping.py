import ast
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/libero'))
audit=importlib.import_module('audit_d29_cross_task_mapping')
verify=importlib.import_module('verify_d29_cross_task_mapping')


def test_label_free_input_and_no_fitting_call(tmp_path):
    source=tmp_path/'states.csv'
    source.write_text('state_id,suite,task_id,episode_id,chunk,score,nstar\nx,s,0,0,0,.5,not_a_label\n')
    rows=audit.score_only_rows(source)
    assert rows[0]['score']=='.5' and 'nstar' not in rows[0]
    tree=ast.parse(Path(audit.__file__).read_text())
    calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)]
    assert not any(isinstance(node.func,ast.Name) and node.func.id=='fit_table' for node in calls)
    primary=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='primary')
    assert not any(isinstance(node,ast.Constant) and node.value=='nstar' for node in ast.walk(primary))


def test_inclusive_disabled_tied_and_fallback():
    table=[]
    for n in range(1,10):
        table.append({'n':n,'theta':None if n<3 else (.5 if n<5 else .7),'status':'disabled' if n<3 else 'enabled'})
    table.append({'n':10,'theta':'+inf','status':'fallback'})
    scores=[.2,.5,np.nextafter(.5,np.inf),.7,np.nextafter(.7,np.inf)]
    assert audit.allocate(scores,table).tolist()==[3,3,5,5,10]
    assert [verify.predict(s,table) for s in scores]==[3,3,5,5,10]


def test_independent_statistics_and_rank_ties():
    spread=[0,1,1,2,3,4]
    verify.check(audit.spread_metrics(spread),verify.spread_metrics(spread))
    values=[3,3,5,7,8,10]
    result=audit.compute_metrics(values)
    assert result['p25_nhat']==verify.quantile(values,.25)
    assert result['p75_nhat']==verify.quantile(values,.75)
    assert sum(result[f'nhat_count_{i}'] for i in range(1,11))==len(values)
    from scipy.stats import spearmanr
    y=[3,6,2,7,8,9]
    assert np.isclose(verify.rho(values,y),spearmanr(values,y).statistic)
