"""Synthetic reference probe checks; no real42 model fitting."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import analyze_reference as a


def fixture():
    rng=np.random.default_rng(20261116)
    rows=[dict(state_id=f'pair{i}',group=f'g{i//2}',index=i%2,task='toy',scene=i//2,
        low_success=bool(i%2),high_success=not bool(i%2),delta_sr=1 if i%2==0 else -1) for i in range(8)]
    ordinary=[dict(state_id='ordinary0',group='g0',low_success=True),
              dict(state_id='ordinary1',group='g4',low_success=False)]
    low={name:rng.normal(size=(8,dims)) for name,dims in (('state',5),('action',112),('prefix',9),('world',13))}
    high=low['action']+rng.normal(size=(8,112))*.001
    delta={key:value.copy() for key,value in low.items()};delta['action']=high-low['action']
    supplement={name:rng.normal(size=(2,x.shape[1])) for name,x in low.items()}
    refs={row['state_id']:rng.normal(size=112) for row in rows if row['index']>0}
    return dict(rows=rows,ordinary=ordinary,low=low,high_action=high,delta=delta,supplement=supplement),refs


class ReferenceTests(unittest.TestCase):
    def test_quality_and_paid_ranker_reproduce_v4_all_families(self):
        data,refs=fixture()
        for family in a.FAMILIES:
            old=a.v4.fit_fold(data,'g0',family,'rms_pair')
            new=a.fit_fold(data,refs,'g0',family)
            for key in ('low','ordinary','low_logit','preference'):
                np.testing.assert_array_equal(new[key],old[key])
            self.assertEqual(new['info']['acquisition']['fit'],old['info']['acquisition']['fit'])
            self.assertEqual(new['info']['acquisition_training_pair_state_indices'],old['info']['acquisition_training_pair_state_indices'])
            self.assertEqual(new['info']['acquisition_training_candidates'],old['info']['acquisition_training_candidates'])

    def test_reference_uses_current_context_only_action_changes(self):
        data,refs=fixture(); original=copy.deepcopy(data['low'])
        actual=a.reference_modalities(data,[1,3],refs)
        for key in ('state','prefix','world'):
            np.testing.assert_array_equal(actual[key],data['low'][key][[1,3]])
        np.testing.assert_array_equal(actual['action'],np.stack([refs['pair1'],refs['pair3']]))
        for key in original:np.testing.assert_array_equal(data['low'][key],original[key])

    def test_heldout_high_or_labels_cannot_change_acquisition(self):
        data,refs=fixture();first=a.fit_fold(data,refs,'g0','world_action')
        changed=copy.deepcopy(data)
        changed['high_action'][:2]*=1e5
        changed['delta']['action'][:2]=changed['high_action'][:2]-changed['low']['action'][:2]
        for row in changed['rows'][:2]:
            row['high_success']=not row['high_success'];row['low_success']=not row['low_success']
        second=a.fit_fold(changed,refs,'g0','world_action')
        for key in ('low','reference','reference_logit','acquired'):
            np.testing.assert_array_equal(first[key],second[key])
        self.assertEqual(first['info']['acquisition'],second['info']['acquisition'])

    def test_reference_is_not_a_training_row(self):
        data,refs=fixture();first=a.fit_fold(data,refs,'g0','prefix_action')
        other={key:value*1e4 for key,value in refs.items()}
        second=a.fit_fold(data,other,'g0','prefix_action')
        for key in ('low','ordinary','low_logit','preference'):
            np.testing.assert_array_equal(first[key],second[key])
        self.assertEqual(first['info']['acquisition'],second['info']['acquisition'])
        self.assertEqual(second['info']['reference_training_rows'],0)
        self.assertGreater(np.max(np.abs(first['reference']-second['reference'])),1e-8)

    def test_heldout_ordinary_group_isolation(self):
        data,refs=fixture();first=a.fit_fold(data,refs,'g0','world_action')
        changed=copy.deepcopy(data)
        for x in changed['supplement'].values():x[0]*=1e5
        changed['ordinary'][0]['low_success']=False
        second=a.fit_fold(changed,refs,'g0','world_action')
        np.testing.assert_array_equal(first['low'],second['low'])
        np.testing.assert_array_equal(first['reference'],second['reference'])

    def test_fixed_margin_and_postpay_only_selection(self):
        current=np.array([.4,.5,.6,.5,.5])
        reference=np.array([.5,.5,.5,.5+1e-13,.5+1e-10])
        acquired=a.acquire_reference(current,reference)
        np.testing.assert_array_equal(acquired,[True,False,False,False,True])
        selected=a.select_after_acquisition(acquired,[.8,np.nan,np.nan,np.nan,.4])
        np.testing.assert_array_equal(selected,[True,False,False,False,False])
        with self.assertRaises(ValueError):a.acquire_reference([.5],[np.nan])

    def test_all_acquisitions_cost_232_even_if_ranker_keeps_low(self):
        data,_=fixture();rows=data['rows'][:2]
        old=a.v2.old_module(a.v2.PAIRED_ROOT)
        result=a.evaluate(rows,[.4,.4],[.5,.5],[.4,.4],old)
        self.assertEqual(result['acquisitions'],2)
        self.assertEqual(result['selected_high'],0)
        self.assertEqual(result['mean_action_blocks'],232.)
        self.assertEqual(result['net_rescue'],0)

    def test_oof_coverage_retains_firstplans_training_but_no_fake_reference(self):
        data,refs=fixture();cv=a.cross_validate(data,refs,'phase_action')
        np.testing.assert_array_equal(np.isfinite(cv['reference']),[False,True]*4)
        np.testing.assert_array_equal(cv['acquired'][::2],np.zeros(4,dtype=bool))
        self.assertTrue(np.isfinite(cv['low']).all())
        self.assertEqual(len(cv['folds']),5)
        for fold in cv['folds']:
            training=fold['acquisition_training_pair_state_indices']
            self.assertTrue(any(data['rows'][i]['index']==0 for i in training))
            self.assertNotIn(fold['held_out_group'],fold['training_groups'])

    def test_fixed_candidate_priority(self):
        models={f:dict(eligible_for_new_rollout=False) for f in a.FAMILIES}
        self.assertIsNone(a.choose_rollout_candidate(models)['selected_family'])
        models['phase_action']['eligible_for_new_rollout']=True
        models['prefix_action']['eligible_for_new_rollout']=True
        self.assertEqual(a.choose_rollout_candidate(models)['selected_family'],'prefix_action')
        models['world_action']['eligible_for_new_rollout']=True
        self.assertEqual(a.choose_rollout_candidate(models)['selected_family'],'world_action')

    def test_reference_source_binding_and_unlabelled_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); source=root/'previous.npz'; path=root/'cases.json'
            previous=np.arange(32*14,dtype=np.float32).reshape(32,14)
            np.savez(source,action=previous)
            current=(previous+1)[:8].reshape(1,-1).astype(np.float64)
            row=dict(state_id='s',group='g',task='toy',scene=3,index=1,low=dict(action_sha256='current_full_hash'))
            case=dict(state_id='s',group='g',task='toy',scene=3,index=1,
                reference_action=previous[8:16].tolist(),reference_action_sha256=a.action_sha(previous[8:16]),
                current97_action_sha256='current_full_hash',current97_first8_sha256=a.action_sha(current[0]),
                reference_has_observed_quality_label=False,reference_for_training=False,
                previous=dict(input_path=str(source),input_sha256=a.sha(source),plan_index=0,
                              action_sha256=a.action_sha(previous)))
            document=dict(rows=[case],source_files={str(source):a.sha(source)})
            path.write_text(json.dumps(document));data=dict(rows=[row],low=dict(action=current))
            refs,_,_=a.load_references(path,data)
            np.testing.assert_array_equal(refs['s'],previous[8:16].reshape(-1))
            for field,value in [('current97_action_sha256','wrong'),('reference_has_observed_quality_label',True),
                                ('reference_for_training',True),('reference_action_sha256','wrong')]:
                bad=copy.deepcopy(document);bad['rows'][0][field]=value;path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):a.load_references(path,data)
            bad=copy.deepcopy(document);replacement=previous[:8]
            bad['rows'][0]['reference_action']=replacement.tolist()
            bad['rows'][0]['reference_action_sha256']=a.action_sha(replacement)
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):a.load_references(path,data)
            bad=copy.deepcopy(document);bad['rows'].append(case);path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):a.load_references(path,data)

    def test_frozen_prediction_comparison_detects_drift(self):
        data,refs=fixture();cv=a.cross_validate(data,refs,'phase_action')
        records=[]
        for i,row in enumerate(data['rows']):
            records.append(dict(dataset='paired',state_id=row['state_id'],family='phase_action',variant='rms_pair',
                low_quality=float(cv['low'][i]),low_logit=float(cv['low_logit'][i]),
                paid_pair_preference_offline=float(cv['preference'][i])))
        for i,row in enumerate(data['ordinary']):
            records.append(dict(dataset='ordinary',state_id=row['state_id'],family='phase_action',variant='rms_pair',
                                low_quality=float(cv['ordinary'][i])))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'predictions.json';path.write_text(json.dumps(records))
            identity=a.compare_frozen(data['rows'],data['ordinary'],'phase_action',cv,path)
            self.assertTrue(identity['unchanged'])
            cv['low'][0]+=.001
            with self.assertRaises(AssertionError):a.compare_frozen(data['rows'],data['ordinary'],'phase_action',cv,path)


if __name__=='__main__':unittest.main()
