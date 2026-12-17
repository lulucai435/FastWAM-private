"""Synthetic-only checks for shared supervision and causal low acquisition."""
import copy
import unittest
import numpy as np
import analyze_v3 as a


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


class SharedQualityTests(unittest.TestCase):
    def test_actual_both_candidate_labels_enter_training(self):
        data=fixture();x,y,g,train,test,st,ss=a.training_candidates(data,'g0')
        self.assertEqual(len(y),2*len(train)+len(st))
        np.testing.assert_array_equal(y[:len(train)],[data['rows'][i]['low_success'] for i in train])
        np.testing.assert_array_equal(y[len(train):2*len(train)],[data['rows'][i]['high_success'] for i in train])
        np.testing.assert_array_equal(x['action'][len(train):2*len(train)],data['high_action'][train])
        self.assertNotIn('g0',g)
        self.assertEqual(set(x),{'state','action','prefix','world'})

    def test_heldout_high_values_and_labels_cannot_change_low_quality(self):
        data=fixture();first=a.fit_fold(data,'g0','world_action')
        mutated=copy.deepcopy(data)
        mutated['high_action'][:2]*=1e6
        mutated['delta']['action'][:2]=mutated['high_action'][:2]-mutated['low']['action'][:2]
        for row in mutated['rows'][:2]:row['high_success']=not row['high_success']
        second=a.fit_fold(mutated,'g0','world_action')
        np.testing.assert_allclose(first[2],second[2],atol=1e-12,rtol=0)
        np.testing.assert_allclose(first[3],second[3],atol=1e-12,rtol=0)

    def test_training_high_labels_really_affect_shared_head(self):
        data=fixture();first=a.fit_fold(data,'g0','phase_action')
        mutated=copy.deepcopy(data)
        for row in mutated['rows'][2:]:row['high_success']=True
        second=a.fit_fold(mutated,'g0','phase_action')
        self.assertGreater(float(np.max(np.abs(first[2]-second[2]))),1e-6)

    def test_every_test_label_excluded(self):
        data=fixture();first=a.fit_fold(data,'g0','prefix_action')
        mutated=copy.deepcopy(data)
        for row in mutated['rows']+mutated['ordinary']:
            if row['group']=='g0':
                row['low_success']=not row['low_success']
                if 'high_success' in row:row['high_success']=not row['high_success']
        second=a.fit_fold(mutated,'g0','prefix_action')
        for i in (2,3,4,5):np.testing.assert_allclose(first[i],second[i],atol=1e-12,rtol=0)

    def test_same_scene_supplement_excluded_from_scaling_and_fit(self):
        data=fixture();first=a.fit_fold(data,'g0','world_action')
        mutated=copy.deepcopy(data)
        for value in mutated['supplement'].values():value[0]*=1e6
        second=a.fit_fold(mutated,'g0','world_action')
        np.testing.assert_allclose(first[2],second[2],atol=1e-12,rtol=0)
        self.assertEqual(first[-1]['acquisition']['preprocessing'],second[-1]['acquisition']['preprocessing'])
        self.assertNotIn(0,first[-1]['acquisition_training_supplement_indices'])

    def test_ranker_predictions_identical_to_v2(self):
        data=fixture()
        for family in a.FAMILIES:
            for held_out in ('g0','g2','g4'):
                new=a.fit_fold(data,held_out,family)
                old=a.v2.fit_fold(data,held_out,family)
                np.testing.assert_array_equal(new[4],old[4])
                self.assertEqual(new[-1]['ranking'],old[-1]['ranking'])

    def test_supplement_cannot_change_ranker(self):
        data=fixture();first=a.fit_fold(data,'g0','world_action')
        mutated=copy.deepcopy(data)
        for row in mutated['ordinary']:row['low_success']=not row['low_success']
        for value in mutated['supplement'].values():value*=1e6
        second=a.fit_fold(mutated,'g0','world_action')
        np.testing.assert_array_equal(first[4],second[4])

    def test_high_and_low_context_identical_and_no_budget_identity(self):
        data=fixture();high=a.high_modalities(data)
        for key in ('state','prefix','world'):np.testing.assert_array_equal(high[key],data['low'][key])
        self.assertEqual(set(high),set(data['low']))
        np.testing.assert_array_equal(high['action'],data['high_action'])

    def test_all_action_coordinates_retained(self):
        result=a.fit_fold(fixture(),'g0','world_action')
        modalities=result[-1]['acquisition']['preprocessing']['modalities']
        self.assertEqual(modalities['action']['input_dimensions'],112)
        self.assertEqual(modalities['action']['retained_dimensions'],112)
        self.assertEqual(modalities['world']['retained_dimensions'],13)

    def test_no_discordant_ranker_retains_low(self):
        data=fixture()
        for row in data['rows']:row['high_success']=row['low_success']
        result=a.fit_fold(data,'g0','phase_action')
        np.testing.assert_array_equal(result[4],[.5,.5])

    def test_low_only_decision_and_paid_cost(self):
        acquired,selected=a.v2.decisions([.9,.1,.1,.5],[np.nan,.9,.1,.9])
        np.testing.assert_array_equal(acquired,[False,True,True,False])
        np.testing.assert_array_equal(selected,[False,True,False,False])
        np.testing.assert_array_equal(97+135*acquired.astype(int),[97,232,232,97])

    def test_full_oof_coverage_and_training_priors(self):
        data=fixture();cv=a.cross_validate(data,'phase_action')
        self.assertEqual(len(cv['folds']),5)
        for key in ('low','high','preference','prior'):
            self.assertEqual(cv[key].shape,(8,));self.assertTrue(np.isfinite(cv[key]).all())
        self.assertEqual(cv['ordinary'].shape,(2,))
        for fold in cv['folds']:
            x,y,g,*_=a.training_candidates(data,fold['held_out_group'])
            expected=float(a.v2.scene_weights(g)@y)
            self.assertAlmostEqual(fold['acquisition']['fit']['scene_equal_success_prevalence'],expected)

    def test_fixed_rollout_selection_unchanged(self):
        models={family:dict(retrospective_functional_and_block_screen=True) for family in a.FAMILIES}
        self.assertEqual(a.v2.choose_rollout_candidate(models,'augmented')['selected_family'],'world_action')
        models['world_action']['retrospective_functional_and_block_screen']=False
        self.assertEqual(a.v2.choose_rollout_candidate(models,'augmented')['selected_family'],'prefix_action')
        self.assertIsNone(a.v2.choose_rollout_candidate(models,'paired_only')['selected_family'])


if __name__=='__main__':unittest.main()
