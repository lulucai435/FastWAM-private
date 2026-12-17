import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
SOURCE=Path('/data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1/jobs/operations_20261105_v1/operations.py')
spec=importlib.util.spec_from_file_location('weighted_operations_test',SOURCE)
op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
class OperationsTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.root=Path(self.tmp.name)/'sr';self.ops=self.root/'jobs/operations'
  self.directory=self.ops/'shard0/attempt1';self.directory.mkdir(parents=True)
  self.stack=[]
  for name,value in [('ROOT',self.root),('OPS',self.ops)]:
   p=patch.object(op,name,value);p.start();self.addCleanup(p.stop)
  op.common.write(self.ops/'MANIFEST.json',{'files':{}})
  op.common.write(self.directory/'INVENTORY.json',dict(shard=0,existing_worker_attempt_dirs=[],existing_failure_sha256=None))
  op.common.write(self.directory/'WORKER_STARTED.json',{'started':True})
 def classify(self):return op.failure_classification(self.directory)
 def test_abrupt_worker_loss_is_only_inferred_preemption(self):
  d=self.classify();self.assertTrue(d['retry_permitted']);self.assertEqual(d['classification'],'preemption-consistent')
 def test_python_or_nonzero_exit_halts(self):
  (self.directory/'wrapper.log').write_text('Traceback (most recent call last):\nAssertionError: gate')
  self.assertFalse(self.classify()['retry_permitted'])
  (self.directory/'wrapper.log').unlink()
  (self.directory/'exit_code.txt').write_text('137\n')
  self.assertIn('explicit_nonzero_wrapper_exit',self.classify()['exclusion_reasons'])
 def test_oom_halts(self):
  p=self.directory/'telemetry';p.mkdir()
  (p/'x.jsonl').write_text(json.dumps({'cgroup_memory':[{'events':{'oom':1,'oom_kill':1},'local_events':{}}]})+'\n')
  self.assertIn('explicit_cgroup_oom',self.classify()['exclusion_reasons'])
 def test_missing_start_or_ambiguous_instances_halts(self):
  (self.directory/'WORKER_STARTED.json').unlink()
  self.assertFalse(self.classify()['retry_permitted'])
  op.common.write(self.directory/'WORKER_STARTED.json',{})
  for n in ['a','b']:(self.root/'jobs/0/attempts'/n).mkdir(parents=True)
  self.assertIn('ambiguous_multiple_worker_instances',self.classify()['exclusion_reasons'])
 def test_active_same_shard_blocks_but_other_research_does_not(self):
  active=[dict(name='pt-existing',state='RUNNING',display_name='fastwam-weighted138-sr-s0-20261105-a1')]
  with patch.object(op,'workspace_jobs',return_value=active),self.assertRaises(AssertionError):op.no_active_same_shard(0)
  active[0]['display_name']='world-read-microbenchmark-20261105'
  with patch.object(op,'workspace_jobs',return_value=active):op.no_active_same_shard(0)
 def test_attempt_bounds_and_ambiguous_create_never_duplicate(self):
  for n in [0,4]:
   with self.assertRaises(AssertionError):op.attempt_dir(0,n)
  op.common.write(self.directory/'plan.json',{'name':'fixture'})
  op.common.write(self.directory/'CREATE_ATTEMPT.json',{'attempted':True})
  with patch.object(op,'verify'),patch.object(op.original,'matching',return_value=[]),patch.object(op.original,'call') as cloud:
   with self.assertRaises(AssertionError):op.launch(0,1)
   cloud.assert_not_called()
 def test_partial_archive_is_hashed_idempotent_and_completed_file_untouched(self):
  (self.directory/'INVENTORY.json').unlink()
  protected=self.root/'runs/task_a'/op.METHOD/'episodes/0000.json';op.common.write(protected,{'completed_fixture':True})
  digest=op.common.sha(protected)
  pre=self.root/'gpu_preflight/runs/adjust_bottle_0';op.common.write(pre/'STARTED.json',{'partial_fixture':True})
  (pre/'console.log').write_text('interrupted')
  partial=protected.parent/'0001.plans.jsonl';partial.write_text('partial plan\n')
  with patch.object(op,'no_active_same_shard'),patch.object(op,'completed_inventory',return_value=([{'task':'task_a','episode_id':0}], [('task_a',1)],{str(protected):digest})):
   op.prepare_attempt(0,1);op.prepare_attempt(0,1)
  self.assertFalse(pre.exists());self.assertFalse(partial.exists());self.assertEqual(op.common.sha(protected),digest)
  inv=op.verify_inventory(self.directory);self.assertEqual(len(inv['archived_files']),3)
if __name__=='__main__':unittest.main(verbosity=2)
