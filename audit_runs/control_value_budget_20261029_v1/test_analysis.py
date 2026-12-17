"""CPU gates for actual allocation code, budget labels and prefix transforms."""
import itertools
import json
import tempfile
from pathlib import Path
import numpy as np
from analyze import errors,target_labels,reconstruct,oracle,CALLS,allocation,ridge_fit,predict
from readout import pool_codes,segment_codes,token_projection,episode_folds,semantic_features


def main():
    rng=np.random.default_rng(29)
    # The deployed metric only sees first8 actions; 24 future positions cannot affect it.
    actions=rng.normal(size=(5,4,32,14));e=errors(actions)
    altered=actions.copy();altered[:,:,8:]+=10000
    assert np.array_equal(e,errors(altered)) and np.array_equal(e[:,0],np.zeros(5))
    for objective in ('log_errors','direct_gains'):
        y=target_labels(e,objective)
        assert np.allclose(reconstruct(y,objective),e,rtol=1e-7,atol=1e-7)
    # Negative 50->25 gain must survive target encoding (ACS masks are not nested).
    deliberately_nonmonotonic=np.array([[0.,.4,.2,.8]])
    assert target_labels(deliberately_nonmonotonic,'direct_gains')[0,1]<0
    assert np.allclose(reconstruct(target_labels(deliberately_nonmonotonic,'direct_gains'),'direct_gains'),deliberately_nonmonotonic)
    # Compare exact multiple-choice DP with exhaustive allocation on a small counterexample.
    es=np.abs(rng.normal(size=(4,4)));es[:,0]=0
    for target in (165,192,232):
        ix=oracle(es,target*len(es));actual=es[np.arange(len(es)),ix].sum()
        brute=min(sum(es[i,j] for i,j in enumerate(js)) for js in itertools.product(range(4),repeat=4)
                  if sum(CALLS[j] for j in js)<=target*4)
        assert np.isclose(actual,brute)
    # Training-only standardization: inference on a new batch cannot mutate model parameters.
    x=rng.normal(size=(25,8));y=rng.normal(size=(25,3));m=ridge_fit(x,y,10.)
    before=predict(m,x).copy();predict(m,rng.normal(size=(4,8))*1e5)
    assert np.array_equal(before,predict(m,x))
    # Group folds never split neighboring states of one episode across fit/held-out.
    rows=[dict(episode_index=i//3) for i in range(18)]
    covered=[]
    for fit,hold in episode_folds(rows,np.arange(18)):
        assert not {rows[i]['episode_index'] for i in fit}&{rows[i]['episode_index'] for i in hold}
        covered.extend(hold.tolist())
    assert sorted(covered)==list(range(18))
    # Same width comparison, and segmentation preserves timing lost by global pooling.
    z=rng.normal(size=(2,32,96));proj=token_projection()
    pooled=pool_codes(z);segmented=segment_codes(z,proj)
    assert pooled.shape==segmented.shape==(2,192)
    rev=z[:,::-1]
    assert np.allclose(pool_codes(z),pool_codes(rev))
    assert not np.allclose(segment_codes(z,proj),segment_codes(rev,proj))
    # Semantic feature builder accepts predictions only: future Full labels are absent.
    predictions={(kind,site):rng.normal(size=(2,5)) for kind in ('pca','sae','bsf')
                 for site in ('prefix_l2','prefix_l14','prefix_l29')}
    fs=semantic_features(np.zeros((2,19)),predictions,np.ones(5))
    assert len(fs)==9 and all(v.shape[0]==2 and np.isfinite(v).all() for v in fs.values())
    # Exercise the actual fit/freeze/evaluate receipt flow on independent synthetic episodes.
    import analyze
    import trial
    old_root,old_analysis_root,old_load=trial.ROOT,analyze.ROOT,analyze.load
    with tempfile.TemporaryDirectory(prefix='control-value-test-') as tmp:
        try:
            trial.ROOT=analyze.ROOT=Path(tmp)
            (Path(tmp)/'MANIFEST.json').write_text('{"files":{}}\n')
            devrows=[dict(id=i,split='train' if i<8 else 'validation',episode_index=i//4,
                          task_index=i%2) for i in range(12)]
            testrows=[dict(id=i,split='test',episode_index=10+i//2,task_index=i%2) for i in range(4)]
            devactions=rng.normal(size=(12,4,32,14));testactions=rng.normal(size=(4,4,32,14))
            devx=rng.normal(size=(12,3));testx=rng.normal(size=(4,3))
            def fake_load(lane,group):
                assert lane=='readout'
                return (devrows,{'small':devx},devactions) if group=='development' else (testrows,{'small':testx},testactions)
            analyze.load=fake_load
            analyze.fit('readout')
            assert trial.checked(Path(tmp)/'fit/readout')
            frozen=json.loads((Path(tmp)/'fit/readout/SELECTION.json').read_text())
            assert frozen['test_accessed'] is False
            analyze.evaluate('readout')
            assert trial.checked(Path(tmp)/'evaluation/readout')
            report=json.loads((Path(tmp)/'evaluation/readout/RESULTS.json').read_text())
            assert report['states']==4 and len(report['methods'])==6
            # Rerunning completed phases is idempotent.
            analyze.fit('readout');analyze.evaluate('readout')
        finally:
            trial.ROOT,analyze.ROOT,analyze.load=old_root,old_analysis_root,old_load
    print('ANALYSIS_TESTS_PASSED',flush=True)


if __name__=='__main__':main()
