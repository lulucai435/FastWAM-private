"""Finite cloud-release orchestration: no release before GPU proof, no retries."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import monitor
from run_common import read, write, sha


class MonitorTests(unittest.TestCase):
    def fixture(self, root):
        for i in range(3):
            write(root / f'jobs/{i}/plan.json', dict(name=f'fixture{i}'))
        write(root / 'MANIFEST.json', dict(fixture=True))

    def test_no_gate_never_creates_another_job(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            def fake_status(shards, status):
                self.assertEqual(tuple(shards), (0,))
                self.assertTrue(status)
                write(root / 'CURRENT_ATTEMPTS.json', dict(jobs={'0':dict(state='RUNNING')}))
            with patch.object(monitor, 'ROOT', root), patch.object(monitor, 'STATUS', root/'jobs/MONITOR.json'), \
                 patch.object(monitor.submit, 'matching', return_value=[dict(name='pilot')]), \
                 patch.object(monitor.submit, 'main', side_effect=fake_status) as submit, \
                 patch.object(monitor, 'check_complete') as gate, \
                 patch.object(monitor.time, 'monotonic', side_effect=[0, 0, 1, monitor.MAX_WAIT_SECONDS+1]), \
                 patch.object(monitor.time, 'sleep'):
                with self.assertRaises(TimeoutError):
                    monitor.main()
                self.assertEqual(submit.call_count, 1)
                gate.assert_not_called()

    def test_verified_gate_releases_exactly_two_and_verifies_final_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            write(root / 'gpu_preflight/COMPLETE.json', dict(passed=True))
            def fake_submit(shards, status):
                if status:
                    write(root / 'CURRENT_ATTEMPTS.json', dict(jobs={str(i):dict(state='SUCCEEDED') for i in shards}))
            def fake_analyze(*args, **kwargs):
                self.assertIn('--final', args[0])
                write(root/'results/RESULTS.json', dict(complete=True))
                write(root/'results/COMPLETE.json', dict(complete=True, files={'RESULTS.json':sha(root/'results/RESULTS.json')}))
            with patch.object(monitor, 'ROOT', root), patch.object(monitor, 'STATUS', root/'jobs/MONITOR.json'), \
                 patch.object(monitor.submit, 'matching', side_effect=[[dict(name='pilot')], [], []]), \
                 patch.object(monitor.submit, 'main', side_effect=fake_submit) as submit, \
                 patch.object(monitor, 'check_complete', return_value={'passed':True}) as gate, \
                 patch.object(monitor.subprocess, 'run', side_effect=fake_analyze):
                monitor.main()
                gate.assert_called_once()
                self.assertEqual(submit.call_args_list[0].args, ([1], False))
                self.assertEqual(submit.call_args_list[1].args, ([2], False))
                self.assertEqual(submit.call_args_list[2].args, ((0,1,2), True))
                self.assertEqual(read(root/'jobs/MONITOR.json')['state'], 'COMPLETE')
                self.assertTrue(read(root/'jobs/MONITOR_COMPLETE.json')['complete'])


if __name__ == '__main__':
    unittest.main()
