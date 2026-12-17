import sys
from pathlib import Path
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import controller_guard as guard
class GuardTests(unittest.TestCase):
 def test_cancelled_states_halt_before_any_submit(self):
  for state in ('STOPPED','CANCELLED','CANCELED'):
   with self.subTest(state=state),patch.object(guard,'ORIGINAL_INSPECT',return_value={'state':state,'job':'fixture'}),patch.object(guard.operation,'launch') as launch:
    with self.assertRaises(guard.CancellationGuard):guard.guarded_inspect(0,1)
    launch.assert_not_called()
 def test_other_states_retain_original_checks(self):
  for state in ('FAILED','SUCCEEDED','QUEUEING','RUNNING','SUSPENDED'):
   result={'state':state,'job':'fixture'}
   with self.subTest(state=state),patch.object(guard,'ORIGINAL_INSPECT',return_value=result):
    self.assertIs(guard.guarded_inspect(0,1),result)
 def test_overlay_changes_only_retry_set_and_inspection(self):
  launch,classification=guard.operation.launch,guard.operation.failure_classification
  with patch.object(guard.operation,'RETRYABLE',guard.operation.RETRYABLE.copy()),patch.object(guard.operation,'inspect',guard.operation.inspect):
   guard.install_guard()
   self.assertEqual(guard.operation.RETRYABLE,{'FAILED'})
   self.assertIs(guard.operation.inspect,guard.guarded_inspect)
   self.assertIs(guard.operation.launch,launch)
   self.assertIs(guard.operation.failure_classification,classification)
   self.assertEqual(guard.operation.MAX_ATTEMPTS,3)
   self.assertEqual(guard.operation.MAX_SECONDS,86400)
 def test_frozen_old_and_guard_sources_validate(self):guard.verify_guard()
if __name__=='__main__':unittest.main(verbosity=2)
