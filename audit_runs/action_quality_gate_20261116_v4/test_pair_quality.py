"""Synthetic checks; never fit or inspect the real42 outcomes."""
import copy
import unittest
import numpy as np
from scipy.special import expit
import analyze_v4 as a
from pair_quality import PairedKernelLogistic,scene_weights


def fixture():
    rng=np.random.default_rng(314159)
    rows=[dict(state_id=f'pair{i}',group=f'g{i//2}',index=i,task='toy',scene=i//2,
        low_success=bool(i%2),high_success=not bool(i%2),delta_sr=1 if i%2==0 else -1) for i in range(8)]
    ordinary=[dict(state_id='ordinary0',group='g0',low_success=True),
              dict(state_id='ordinary1',group='g4',low_success=False)]
    low={name:rng.normal(size=(8,dims)) for name,dims in (('state',5),('action',112),('prefix',9),('world',13))}
    high=low['action']+rng.normal(size=(8,112))*1e-3
    delta={key:value.copy() for key,value in low.items()};delta['action']=high-low['action']
    supplement={name:rng.normal(size=(2,x.shape[1])) for name,x in low.items()}
    return dict(rows=rows,ordinary=ordinary,low=low,high_action=high,delta=delta,supplement=supplement)


def basic():
    rng=np.random.default_rng(17)
    low=rng.normal(size=(4,7));high=low+rng.normal(size=(4,7))*.05
    x=np.r_[low,high]
    return x@x.T,np.array([0,1,0,1,1,0,1,0]),np.array(['g0','g0','g1','g2']*2),np.c_[np.arange(4),np.arange(4)+4]


class PairQualityTests(unittest.TestCase):
    def test_finite_difference_gradient_both_variants(self):
        gram,y,g,p=basic()
        for variant in a.VARIANTS:
            model=PairedKernelLogistic().fit(gram,y,g,p,variant)
            beta=np.linspace(-.13,.17,len(model.beta));_,grad=model.objective(beta)
            numeric=np.empty_like(beta)
            for i in range(len(beta)):
                plus=beta.copy();minus=beta.copy();plus[i]+=1e-6;minus[i]-=1e-6
                numeric[i]=(model.objective(plus)[0]-model.objective(minus)[0])/2e-6
            np.testing.assert_allclose(grad,numeric,atol=2e-8,rtol=2e-6)

    def test_zero_pair_weight_reproduces_v3(self):
        gram,y,g,p=basic()
        expected=a.v2.KernelLogistic().fit(gram,y,g).predict(gram)
        for variant in a.VARIANTS:
            actual=PairedKernelLogistic().fit(gram,y,g,p,variant,pair_weight=0).predict(gram)
            np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)

    def test_pair_swap_preserves_loss_and_gradient(self):
        gram,y,g,p=basic()
        for variant in a.VARIANTS:
            first=PairedKernelLogistic().fit(gram,y,g,p,variant)
            second=PairedKernelLogistic().fit(gram,y,g,p[:,::-1],variant)
            beta=np.linspace(-.1,.2,len(first.beta))
            self.assertAlmostEqual(first.objective(beta)[0],second.objective(beta)[0],places=12)
            np.testing.assert_allclose(first.objective(beta)[1],second.objective(beta)[1],atol=1e-12)
            np.testing.assert_allclose(first.predict(gram),second.predict(gram),atol=1e-10)

    def test_global_scene_weighted_rms_and_no_intercept_pair_gradient(self):
        gram,y,g,p=basic();model=PairedKernelLogistic().fit(gram,y,g,p,'rms_pair')
        expected=np.sqrt(scene_weights(g[p[:,0]])@np.sum(model.raw_pair_design[:,1:]**2,axis=1))
        self.assertAlmostEqual(expected,model.pair_scale,places=14)
        np.testing.assert_array_equal(model.raw_pair_design[:,0],np.zeros(len(p)))
        self.assertEqual(model.components(model.beta)['effective_pair_gradient'][0],0.)
        self.assertEqual(model.penalized[0],0.)

    def test_zero_represented_pair_falls_back_to_bce(self):
        x=np.array([[1.,2.],[3.,4.],[1.,2.],[3.,4.]])
        gram=x@x.T;y=np.array([0,1,1,0]);g=np.array(['g0','g1','g0','g1']);p=np.array([[0,2],[1,3]])
        model=PairedKernelLogistic().fit(gram,y,g,p,'rms_pair')
        self.assertEqual(model.effective_pair_weight,0.)
        self.assertIsNotNone(model.fit_info['fallback'])
        np.testing.assert_allclose(model.predict(gram),a.v2.KernelLogistic().fit(gram,y,g).predict(gram),atol=1e-10)

    def test_one_zero_pair_retained_with_constant_loss(self):
        gram,y,g,p=basic();x=np.linalg.eigh(gram)
        gram[4]=gram[0];gram[:,4]=gram[:,0]
        model=PairedKernelLogistic().fit(gram,y,g,p,'rms_pair')
        self.assertEqual(model.fit_info['training_pairs'],4)
        self.assertGreater(model.effective_pair_weight,0.)
        self.assertGreaterEqual(model.fit_info['zero_represented_pairs'],1)
        self.assertTrue(np.isfinite(model.objective(model.beta)[0]))

    def test_prediction_uses_original_single_candidate_logit(self):
        gram,y,g,p=basic();model=PairedKernelLogistic().fit(gram,y,g,p,'rms_pair')
        np.testing.assert_array_equal(model.predict(gram),expit(model.predict_logit(gram)))
        self.assertGreater(float(np.max(np.abs(model.predict(gram)-expit(model.predict_logit(gram)/model.pair_scale)))),1e-4)

    def test_invalid_pair_rejected(self):
        gram,y,g,p=basic()
        with self.assertRaises(ValueError):PairedKernelLogistic().fit(gram,y,g,[[0,3]])
        with self.assertRaises(ValueError):PairedKernelLogistic().fit(gram,y,g,[[0,1],[0,0]])

    def test_pair_indices_are_local_training_candidate_positions(self):
        data=fixture();fold=a.fit_fold(data,'g1','world_action')
        train=np.array(fold['info']['acquisition_training_pair_state_indices'])
        pairs=np.array(fold['info']['quality_pair_candidate_indices'])
        np.testing.assert_array_equal(pairs[:,0],np.arange(len(train)))
        np.testing.assert_array_equal(pairs[:,1],np.arange(len(train))+len(train))
        self.assertNotIn(2,fold['info']['quality_pair_state_indices'])
        self.assertNotIn('g1',fold['info']['quality_pair_scene_groups'])

    def test_heldout_high_cannot_affect_low_quality_or_pair_scale(self):
        data=fixture()
        for variant in a.VARIANTS:
            first=a.fit_fold(data,'g0','world_action',variant)
            changed=copy.deepcopy(data);changed['high_action'][:2]*=1e4
            changed['delta']['action'][:2]=changed['high_action'][:2]-changed['low']['action'][:2]
            for row in changed['rows'][:2]:row['high_success']=not row['high_success']
            second=a.fit_fold(changed,'g0','world_action',variant)
            np.testing.assert_array_equal(first['low'],second['low'])
            self.assertEqual(first['pair_scale'],second['pair_scale'])

    def test_heldout_scene_supplement_cannot_fit_scalers_or_loss(self):
        data=fixture();first=a.fit_fold(data,'g0','prefix_action')
        changed=copy.deepcopy(data)
        for x in changed['supplement'].values():x[0]*=1e4
        changed['ordinary'][0]['low_success']=False
        second=a.fit_fold(changed,'g0','prefix_action')
        np.testing.assert_array_equal(first['low'],second['low'])
        self.assertEqual(first['info']['acquisition']['preprocessing'],second['info']['acquisition']['preprocessing'])

    def test_paid_ranker_unchanged(self):
        data=fixture()
        for family in a.FAMILIES:
            old=a.v2.fit_fold(data,'g0',family)
            for variant in a.VARIANTS:
                new=a.fit_fold(data,'g0',family,variant)
                np.testing.assert_array_equal(old[4],new['preference'])

    def test_stable_pair_energy_formula_matches_retained_design(self):
        result=a.fit_fold(fixture(),'g0','world_action')
        energy=result['info']['acquisition']['pair_energy']
        self.assertGreater(energy['weighted_full_rms'],0)
        self.assertAlmostEqual(energy['retained_energy_fraction'],1.,places=6)
        self.assertAlmostEqual(energy['weighted_retained_rms'],result['pair_scale'],places=12)

    def test_no_discordant_pairs_finite_fallback(self):
        data=fixture()
        for row in data['rows']:row['high_success']=row['low_success']
        result=a.fit_fold(data,'g0','phase_action')
        self.assertEqual(result['info']['acquisition']['fit']['training_pairs'],0)
        self.assertEqual(result['info']['acquisition']['fit']['pair_weight_effective'],0)
        np.testing.assert_array_equal(result['preference'],[.5,.5])

    def test_oof_coverage_and_candidate_selection_only_primary_variant(self):
        cv=a.cross_validate(fixture(),'phase_action','rms_pair')
        for key in ('low','high','prior','low_logit','high_logit','pair_scale'):
            self.assertEqual(cv[key].shape,(8,));self.assertTrue(np.isfinite(cv[key]).all())
        models={f+'/'+v:dict(retrospective_functional_and_block_screen=(v=='raw_pair')) for f in a.FAMILIES for v in a.VARIANTS}
        self.assertIsNone(a.choose_rollout_candidate(models,'augmented')['selected_family'])
        models['prefix_action/rms_pair']['retrospective_functional_and_block_screen']=True
        self.assertEqual(a.choose_rollout_candidate(models,'augmented')['selected_model'],'prefix_action/rms_pair')
        self.assertIsNone(a.choose_rollout_candidate(models,'paired_only')['selected_family'])


if __name__=='__main__':unittest.main()
