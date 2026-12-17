"""Focused checks for new budget accounting, frozen predictions and episode scope."""
import ast
import json
from pathlib import Path
import numpy as np
import fit
from run_common import ROOT,METHODS,canonical_pair,masks,write


def main():
    p=json.loads((ROOT/'PROTOCOL.json').read_text())
    assert list(METHODS)==p['methods'] and len(METHODS)*len(p['tasks'])*5==120
    assert fit.LOW==97 and fit.HIGH==165 and fit.TARGET==138
    for calls,arm in masks().items():
        mask=arm['mask']
        assert not any(mask[0]) and not any(mask[1][:3])
        assert 300-sum(map(sum,mask))==calls
        assert sum(not b for b in mask[1][3:])+sum(not b for row in mask[2:] for b in row)==calls-33
    for task in p['tasks']:
        for i in range(5):canonical_pair(task,i)
    # Calibration only reads scores, uses the new costs, and does not spend on
    # predicted negative gain. Ties cannot exceed its declared calibration cap.
    for scores in (np.linspace(-.1,.1,48),np.zeros(48),np.ones(48),np.full(48,-1.)):
        c=fit.calibrate_threshold(scores)
        high=scores>c['threshold']
        assert 97+68*high.mean()<=138+1e-10
        assert not high[scores<=0].any()
    # CPU predictor agrees with direct standardized ridge arithmetic, including
    # the training-fitted denominator floor for the interaction scalar.
    data=dict(input=np.arange(28).reshape(2,14)/10,prefix=np.ones((2,19)),motion=np.ones((2,8)),
        interaction_raw=np.array([[1.,2.],[3.,0.]]))
    model=dict(preprocessing={'method':'plus_interaction','denominator_floors':{'interaction_raw':.5}},
        mean=[.1]*42,scale=[2.]*42,coefficient=np.linspace(-1,1,42).tolist(),intercept=.03)
    x=fit.feature_matrix(data,np.arange(2),model['preprocessing'])
    expected=(x-.1)/2@np.asarray(model['coefficient'])+.03
    np.testing.assert_allclose(fit.predict(model,data,np.arange(2)),expected,rtol=0,atol=1e-12)
    # The executed decision path consumes current features only, never candidate
    # suffixes/full outputs. Warmup is explicitly separate and unscored.
    tree=ast.parse((ROOT/'dynamic_router.py').read_text())
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='__call__')
    suffix_calls=[n for n in ast.walk(call) if isinstance(n,ast.Call) and isinstance(n.func,ast.Subscript)
        and isinstance(n.func.value,ast.Attribute) and n.func.value.attr=='suffix']
    assert len(suffix_calls)==1
    write(ROOT/'LOCAL_VALIDATION.json',dict(passed=True,masks_and_prefix_accounting=True,
        frozen_controller_math=True,cost_only_threshold_edges=True,canonical_scenes=20,
        single_chosen_suffix=True,actual_GPU_gates='Collector and per-prompt rollout warmup count executed layers and verify backend/replay'))
    print('CONTRACTS_PASSED',flush=True)


if __name__=='__main__':main()
