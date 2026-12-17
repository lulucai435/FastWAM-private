import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import recovery


class RecoverySafety(unittest.TestCase):
    def test_only_one_attempt_slot(self):
        self.assertEqual(recovery.ops.MAX_ATTEMPTS,1)
        with self.assertRaises(AssertionError):
            recovery.ops.attempt_dir(1,2)

    def terminal_without_submission(self,state):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'jobs').mkdir();here=root/'jobs/recovery';here.mkdir()
            (here/'EPOCH.json').write_text(json.dumps({'deadline_epoch':time.time()+30}))
            with patch.object(recovery,'ROOT',root),patch.object(recovery,'HERE',here), \
                 patch.object(recovery.ops,'verify'), \
                 patch.object(recovery.ops,'inspect',return_value={'state':state,'job':'test-job'}), \
                 patch.object(recovery.ops,'failure_classification',return_value={'retry_permitted':True}) as diagnose, \
                 patch.object(recovery.ops,'launch') as launch:
                recovery.monitor()
                launch.assert_not_called()
                result=json.loads((here/'MONITOR.json').read_text())
                self.assertEqual(result['state'],'HALTED')
                self.assertFalse(result['automatic_resubmission'])
                self.assertEqual(diagnose.call_count,1 if state=='FAILED' else 0)

    def test_failed_does_not_retry(self): self.terminal_without_submission('FAILED')
    def test_cancelled_does_not_retry(self): self.terminal_without_submission('CANCELLED')
    def test_suspended_does_not_duplicate(self): self.terminal_without_submission('SUSPENDED')


if __name__=='__main__': unittest.main()
