"""Adversarial report checks. Synthetic fixtures are never rollout evidence."""
import contextlib,csv,io,json,tempfile,unittest
from pathlib import Path
from aggregate import aggregate
from evidence import preflight_evidence,smoke_evidence,valid_plan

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

if __name__=='__main__':unittest.main(verbosity=2)
