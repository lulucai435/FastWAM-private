"""Adversarial report checks. Synthetic fixtures are never rollout evidence."""
import contextlib,csv,hashlib,io,json,tempfile,unittest
from pathlib import Path
from aggregate import aggregate
from evidence import preflight_evidence,smoke_evidence,valid_plan,resume_evidence
from pair_evidence import canonical_pair_evidence

class ReportingChecks(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='ab-report-test-');self.root=Path(self.tmp.name)
        self.manifest={'code_sha':'c'*64,'protocol_sha':'d'*64,'assets':{b:{'checkpoint_sha':'a'*64,'prototype_sha':'b'*64} for b in ['libero','robotwin']},'calibration_tasks':{'libero':['libero_spatial/0'],'robotwin':['task0']}}
        self.write('EXECUTION_MANIFEST.json',self.manifest);self.write('PROTOTYPE_MANIFEST.json',{})
        p=self.root/'robotwin_source/third_party/RoboTwin/task_config/_eval_step_limit.yml';p.parent.mkdir(parents=True);p.write_text(''.join(f'task{i}: 400\n' for i in range(50)))
    def tearDown(self):self.tmp.cleanup()
    def write(self,path,data):
        p=self.root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data));return p
    def plan(self,method):
        return {'method':method,'layer_calls':[10]*30,'selector_prepare_calls':0 if method=='Full' else 1,
            'mask_hash':'full' if method=='Full' else 'e'*64,'inference_ms':1.,'action_dit_ms':.5,'selector_ms':0.,
            'policy_inference_ms':1.2,'global_plan':0}
    def row(self,method='Full'):
        return {'benchmark':'libero','suite':'libero_spatial','task_id':0,'task_name':'task0','condition':'standard','method':method,
            'episode_id':0,'initial_state_or_scene_seed':'same','instruction':'same','policy_seed':42,'task_seen_by_calibration':True,
            'code_sha':'c'*64,'checkpoint_sha':'a'*64,'prototype_sha':'b'*64,'protocol_sha':'d'*64,'success':False,
            'episode_steps':400,'num_replans':1,'failure_reason':'max_steps','runtime':[self.plan(method)]}
    def episode(self,row,suffix=''):
        return self.write(f'runs/standard/libero/{row["method"]}{suffix}/episodes/libero_spatial/0/standard/0000.json',row)
    def run_report(self):
        with contextlib.redirect_stdout(io.StringIO()):aggregate(self.root)
        return json.loads((self.root/'results/COMPLETION.json').read_text())
    def test_empty_is_missing_not_zero_sr(self):
        c=self.run_report();self.assertFalse(c['complete']);self.assertEqual(c['expected_episodes'],36000)
        rows=list(csv.DictReader((self.root/'results/LIBERO_SR.csv').open()))
        self.assertEqual(len(rows),120);self.assertTrue(all(r['sr']=='' and r['completed_episodes']=='0' for r in rows))

    def trial20(self):
        self.write('TRIAL_BUDGET.json',{'episodes_per_task_condition':20,'episode_ids':list(range(20))})

    def test_twenty_trial_counts_cover_all_tasks_conditions_methods(self):
        self.trial20();c=self.run_report()
        self.assertEqual(c['expected_episodes'],8400)
        rows=list(csv.DictReader((self.root/'results/ROBOTWIN_SR.csv').open()))
        self.assertEqual(len(rows),300)
        self.assertTrue(all(r['expected_episodes']=='20' for r in rows))

    def test_twenty_trial_libero90_remains_separate(self):
        self.trial20();self.write('runs/smoke/libero/LIBERO_COMPATIBILITY.json',{'libero_90':{'tasks':90}})
        self.assertEqual(self.run_report()['expected_episodes'],13800)

    def test_twenty_trial_rejects_extra_historical_episode(self):
        self.trial20();row=self.row();row['episode_id']=20;self.episode(row)
        with self.assertRaises(AssertionError):self.run_report()

    def recovery_manifest(self):
        source=self.root/'recovery_v1/change.py';source.parent.mkdir(exist_ok=True)
        source.write_text('# isolated environment recovery\n')
        files={'change.py':hashlib.sha256(source.read_bytes()).hexdigest()}
        sha=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.write('recovery_v1/RECOVERY_MANIFEST.json',{'base_code_sha':'c'*64,'files':files,'recovery_code_sha':sha})
        return sha,source

    def test_mixed_original_and_recovered_rows_preserve_both_provenances(self):
        sha,_=self.recovery_manifest()
        self.episode(self.row())
        row=self.row('B_shared_50');row['recovery_code_sha']=sha;self.episode(row)
        self.run_report()
        rows=list(csv.DictReader((self.root/'results/PER_EPISODE_RESULTS.csv').open()))
        self.assertEqual({r['recovery_code_sha'] for r in rows},{'',sha})
        source=json.loads((self.root/'results/SOURCE_MANIFEST.json').read_text())
        self.assertEqual(source['recovery_revision']['recovery_code_sha'],sha)

    def test_recovery_source_tampering_rejected(self):
        sha,source=self.recovery_manifest()
        row=self.row();row['recovery_code_sha']=sha;self.episode(row)
        source.write_text('# altered\n')
        with self.assertRaises(AssertionError):self.run_report()

    def test_unidentified_recovery_revision_rejected(self):
        row=self.row();row['recovery_code_sha']='e'*64;self.episode(row)
        with self.assertRaises(AssertionError):self.run_report()
    def test_partial_failure_has_no_complete_sr_or_ci(self):
        self.episode(self.row());c=self.run_report();self.assertEqual(c['episodes'],1);self.assertFalse(c['complete'])
        pairs=list(csv.DictReader((self.root/'results/PAIRED_SR_DIFFERENCES.csv').open()))
        self.assertTrue(all(r['task_bootstrap95_low_pp']=='' for r in pairs))
    def test_compatible_libero90_adds_separate_scope(self):
        self.write('runs/smoke/libero/LIBERO_COMPATIBILITY.json',{'libero_90':{'tasks':90}})
        c=self.run_report();self.assertEqual(c['expected_episodes'],49500);self.assertEqual(c['expected_task_conditions'],690)
    def test_duplicate_episode_rejected(self):
        self.episode(self.row());self.episode(self.row(),'-duplicate')
        with self.assertRaisesRegex(AssertionError,'Duplicate episode'):self.run_report()
    def test_prototype_drift_rejected(self):
        row=self.row();row['prototype_sha']='bad';self.episode(row)
        with self.assertRaises(AssertionError):self.run_report()
    def test_pair_initialization_mismatch_rejected(self):
        self.episode(self.row());row=self.row('B_shared_50');row['initial_state_or_scene_seed']='different';self.episode(row)
        with self.assertRaisesRegex(AssertionError,'Pair mismatch'):self.run_report()
    def test_missing_action_calls_and_repeated_selection_rejected(self):
        p=self.plan('B_shared_50');self.assertTrue(valid_plan(p,'B_shared_50'))
        p['layer_calls'][-1]=9;self.assertFalse(valid_plan(p,'B_shared_50'))
        p=self.plan('B_shared_50');p['selector_prepare_calls']=10;self.assertFalse(valid_plan(p,'B_shared_50'))
    def test_nan_runtime_rejected(self):
        row=self.row();row['runtime'][0]['action_dit_ms']=float('nan');self.episode(row)
        with self.assertRaises(AssertionError):self.run_report()
    def test_marker_without_evidence_is_not_preflight(self):
        p=self.write('PREFLIGHT_PASSED.json',{'code_sha':'c'*64,'passed':True})
        self.assertFalse(preflight_evidence(p,'libero',self.manifest))
    def test_marker_without_episodes_is_not_smoke(self):
        self.write('runs/smoke/libero/STAGE_COMPLETE.json',{'code_sha':'c'*64,'episodes_per_method':3,'methods':['Full','B_shared_50','B_shared_25']})
        self.assertFalse(smoke_evidence(self.root,'libero',self.manifest))

    def canonical(self, benchmark='libero'):
        row=self.row()
        state={'python':[3,[1],None],'numpy':['MT19937',[1],0,0,0.0],'torch':[1,2]}
        if benchmark=='libero':
            row['initial_state_or_scene_seed']='f'*64
            path='pairs/standard/libero/libero_spatial/0/0000.rng.json'
            self.write(path,{'initial_state_sha':'f'*64,'rng':state})
            self.write('pairs/standard/libero/libero_spatial/0/0000.obs.json',{'agentview_image':'e'*64,'robot0_eef_pos':'d'*64})
        else:
            row.update(benchmark='robotwin',suite='robotwin',task_id='task0',condition='demo_clean',initial_state_or_scene_seed=4300000)
            path='pairs/standard/robotwin/task0/demo_clean/0000.json'
            self.write(path,{'episode_id':0,'scene_seed':4300000,'instruction':'same','setup_rng':state,'episode_info':{},
                'observation_hashes':{k:'e'*64 for k in ['head_camera','left_camera','right_camera','joint_state']},
                'actors':[{'name':'bottle','p':[0,0,0],'q':[1,0,0,0]}]})
        return row,self.root/path

    def test_canonical_files_required_despite_equal_seed(self):
        row=self.row()
        self.assertFalse(canonical_pair_evidence(self.root,'standard',row)['verified'])

    def test_libero_canonical_hash_and_rng(self):
        row,path=self.canonical()
        self.assertTrue(canonical_pair_evidence(self.root,'standard',row)['verified'])
        data=json.loads(path.read_text());data['initial_state_sha']='a'*64;path.write_text(json.dumps(data))
        self.assertFalse(canonical_pair_evidence(self.root,'standard',row)['verified'])

    def test_robotwin_canonical_evidence(self):
        row,path=self.canonical('robotwin')
        self.assertTrue(canonical_pair_evidence(self.root,'standard',row)['verified'])
        data=json.loads(path.read_text());data['instruction']='different';path.write_text(json.dumps(data))
        self.assertFalse(canonical_pair_evidence(self.root,'standard',row)['verified'])

    def test_robotwin_missing_camera_rejected(self):
        row,path=self.canonical('robotwin')
        data=json.loads(path.read_text());del data['observation_hashes']['left_camera'];path.write_text(json.dumps(data))
        self.assertFalse(canonical_pair_evidence(self.root,'standard',row)['verified'])

    def test_wrong_stage_cannot_reuse_canonical(self):
        row,path=self.canonical()
        self.assertFalse(canonical_pair_evidence(self.root,'smoke',row)['verified'])

    def test_equal_seed_without_canonical_is_not_paired(self):
        self.episode(self.row());self.episode(self.row('B_shared_50'))
        self.run_report()
        with (self.root/'results/PAIRED_SR_DIFFERENCES.csv').open() as stream:
            pairs=list(csv.DictReader(stream))
        self.assertTrue(all(int(row['paired_episodes'])==0 for row in pairs))

    def test_resume_marker_without_real_evidence_rejected(self):
        self.write('RESUME_VERIFIED_libero.json',{'code_sha':'c'*64,'passed':True})
        self.assertFalse(resume_evidence(self.root,'libero',self.manifest))

if __name__=='__main__':unittest.main(verbosity=2)
