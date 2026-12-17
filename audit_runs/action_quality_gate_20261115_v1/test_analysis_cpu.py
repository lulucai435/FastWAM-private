"""CPU checks for causal gating, source binding and scene split isolation."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import analyze as analysis


def synthetic():
    rng=np.random.default_rng(20261115)
    rows=[];features=[]
    outcomes=[(False,True),(True,False),(True,True),(False,False)]*2
    for i,(low,high) in enumerate(outcomes):
        row=dict(state_id=f'state{i}',task='toy',scene=i//2,group=f'toy/{i//2}',index=i,
                 low_success=low,high_success=high,delta_sr=int(high)-int(low),
                 previous_budget=97 if i else None,primary_eligible=True,prefix_has_high=i==7,
                 current={'sha256':f'input{i}'})
        arrays=dict(proprio=rng.normal(size=14),prefix_hidden=rng.normal(size=(2,5)),
                    world=rng.normal(size=(3,3,4)))
        for budget,label,outcome in [(97,'low',low),(165,'high',high)]:
            action=rng.normal(size=(32,14)).astype(np.float32)
            action[0,0]=int(outcome)
            arrays[f'source_action{budget}']=action
            arrays[f'replay_action{budget}']=np.full_like(action,999)
            row[label]={'action_sha256':hashlib.sha256(action.tobytes()).hexdigest()}
        rows.append(row);features.append(arrays)
    return rows,features


def fixture(root):
    rows,features=synthetic();root=Path(root)
    analysis.write(root/'CASES.json',{'rows':rows});analysis.write(root/'MANIFEST.json',{'files':{}})
    shutil.copyfile(analysis.ROOT/'ANALYSIS_PROTOCOL.json',root/'ANALYSIS_PROTOCOL.json')
    shutil.copyfile(analysis.ROOT/'analyze.py',root/'analyze.py')
    for row,arrays in zip(rows,features):
        folder=root/'features'/row['state_id'];folder.mkdir(parents=True)
        np.savez(folder/'FEATURES.npz',**arrays)
        analysis.write(folder/'METADATA.json',{'state_id':row['state_id']})
        analysis.write(folder/'COMPLETE.json',dict(state_id=row['state_id'],
            features_sha256=analysis.sha(folder/'FEATURES.npz'),metadata_sha256=analysis.sha(folder/'METADATA.json'),
            cases_sha256=analysis.sha(root/'CASES.json'),manifest_sha256=analysis.sha(root/'MANIFEST.json'),
            input_sha256=row['current']['sha256']))
    return rows,features


class AnalysisChecks(unittest.TestCase):
    def test_low_gate_never_reads_unacquired_high_and_ties_retain_low(self):
        low=np.array([.7,.1,.2,.5]);high=np.array([.99,.3,.2,.99])
        acquired,chosen=analysis.decisions(low,high,.5)
        np.testing.assert_array_equal(acquired,[False,True,True,False])
        np.testing.assert_array_equal(chosen,[False,True,False,False])
        high[~acquired]=np.nan
        new_acquired,new_chosen=analysis.decisions(low,high,.5)
        np.testing.assert_array_equal(new_acquired,acquired);np.testing.assert_array_equal(new_chosen,chosen)

    def test_quality_cost_counts_generated_but_rejected_high(self):
        rows,_=synthetic();rows=rows[:2]
        result=analysis.summarize_choice(rows,[True,True],[True,False])
        self.assertEqual(result['mean_action_blocks'],232)
        self.assertEqual(result['selected_high'],1)
        self.assertEqual(result['rescue'],1);self.assertEqual(result['harm'],0)
        with self.assertRaises(ValueError):analysis.summarize_choice(rows,[False,False],[True,False])

    def test_exact_random_expected(self):
        rows,_=synthetic()
        result=analysis.random_expected(rows,4)
        self.assertEqual(result['expected_rescue'],1)
        self.assertEqual(result['expected_harm'],1)
        self.assertEqual(result['mean_action_blocks'],164.5)

    def test_reducer_test_outlier_cannot_change_training_statistics(self):
        rng=np.random.default_rng(1);train=rng.normal(size=(8,20));test=rng.normal(size=(2,20))
        reducer=analysis.Reducer().fit(train)
        before=copy.deepcopy(reducer.info());mean=reducer.mean.copy()
        reducer.transform(test);reducer.transform(test*1e12)
        self.assertEqual(reducer.info(),before);np.testing.assert_array_equal(reducer.mean,mean)

    def test_group_held_out_labels_do_not_change_own_predictions(self):
        rows,features=synthetic();modalities=analysis.make_modalities(rows,features)
        score,folds=analysis.cross_validate(rows,modalities,'world_action','quality_bce_pairwise')
        altered=copy.deepcopy(rows)
        for row in altered[:2]:
            row['low_success']=not row['low_success'];row['high_success']=not row['high_success']
        changed,other_folds=analysis.cross_validate(altered,modalities,'world_action','quality_bce_pairwise')
        np.testing.assert_allclose(score[:2],changed[:2],atol=0,rtol=0)
        for fold in folds:
            self.assertTrue(set(fold['train_state_indices']).isdisjoint(fold['test_state_indices']))
            self.assertNotIn(fold['held_out_group'],fold['training_groups'])
        self.assertEqual(folds[0]['preprocessing'],other_folds[0]['preprocessing'])

    def test_source_action_wins_over_unlabelled_replay(self):
        _,features=synthetic();x=analysis.candidate_arrays(features[0])
        np.testing.assert_array_equal(x[0],features[0]['source_action97'][:8].ravel())
        self.assertFalse(np.all(x==999))

    def test_source_binding_rejects_consistently_rehashed_wrong_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);fixture(root);folder=root/'features/state0'
            with np.load(folder/'FEATURES.npz') as data:arrays={k:data[k] for k in data.files}
            arrays['source_action97'][0,0]+=1
            np.savez(folder/'FEATURES.npz',**arrays)
            record=analysis.read(folder/'COMPLETE.json');record['features_sha256']=analysis.sha(folder/'FEATURES.npz')
            analysis.write(folder/'COMPLETE.json',record)
            with self.assertRaisesRegex(ValueError,'Candidate action does not match'):analysis.load_dataset(root)

    def test_end_to_end_six_models_and_first_history_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);fixture(root)
            result=analysis.analyze(root)
            self.assertEqual(result['states'],8);self.assertEqual(result['scene_groups'],4)
            self.assertEqual(len(result['models']),6)
            self.assertEqual(result['label_counts'],dict(rescue=2,harm=2,both_success=2,both_failure=2))
            for model in result['models'].values():
                self.assertIn('first_plan',model['subgroups']);self.assertIn('history_plan',model['subgroups'])
                self.assertEqual(set(model['subgroups']['all']['thresholds']),{'0.25','0.5','0.75'})
                self.assertEqual(model['subgroups']['all']['ranking']['rescue']['pairs'],2)
            predictions=analysis.read(root/'results/PREDICTIONS.json')
            self.assertEqual(len(predictions),48)
            for row in predictions:
                if not row['acquired']:self.assertIsNone(row['high_score_used_online'])
            self.assertTrue((root/'results/REPORT_ZH.md').exists())


if __name__=='__main__':unittest.main()
