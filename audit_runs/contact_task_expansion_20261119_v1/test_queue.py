import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import queue_local
from common import read, write, sha


class EndWait(Exception):
    pass


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'new'
        self.parent = Path(self.temp.name) / 'prior'
        (self.root / 'jobs/queue_try1').mkdir(parents=True)
        self.patches = [patch.object(queue_local, 'ROOT', self.root),
                        patch.object(queue_local, 'PARENT', self.parent),
                        patch.object(queue_local, 'verify')]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def complete(self):
        write(self.parent / 'MANIFEST.json', {'files': {}})
        write(self.parent / 'results/RESULTS.json', {'status': 'complete'})
        write(self.parent / 'jobs/COMPLETE.json', dict(status='complete', rollouts=36,
              manifest_sha256=sha(self.parent / 'MANIFEST.json'),
              result_sha256=sha(self.parent / 'results/RESULTS.json')))

    def state(self):
        return read(self.root / 'jobs/queue_try1/STATE.json')

    def test_predecessor_must_complete_before_gpu_is_queried(self):
        with patch.object(queue_local.subprocess, 'check_output') as gpu, \
             patch.object(queue_local.time, 'sleep', side_effect=EndWait), \
             patch('launch_local.main') as launch:
            with self.assertRaises(EndWait):
                queue_local.run('try1')
            gpu.assert_not_called()
            launch.assert_not_called()
        self.assertEqual(self.state()['status'], 'waiting_for_predecessor')

    def test_idle_gpu_is_required(self):
        self.complete()
        with patch.object(queue_local.subprocess, 'check_output', return_value='10000\n'), \
             patch.object(queue_local.time, 'sleep', side_effect=EndWait), \
             patch('launch_local.main') as launch:
            with self.assertRaises(EndWait):
                queue_local.run('try1')
            launch.assert_not_called()
        self.assertEqual(self.state()['status'], 'waiting_for_idle_gpu')

    def test_inconsistent_completion_cannot_launch(self):
        self.complete()
        write(self.parent / 'results/RESULTS.json', {'status': 'changed'})
        with patch('launch_local.main') as launch:
            with self.assertRaises(AssertionError):
                queue_local.run('try1')
            launch.assert_not_called()

    def test_complete_and_idle_launches_once(self):
        self.complete()
        def launch(attempt):
            write(self.root / 'jobs' / attempt / 'LAUNCH.json', {'pid': 321})
        with patch.object(queue_local.subprocess, 'check_output', return_value='0\n'), \
             patch('launch_local.main', side_effect=launch) as called:
            queue_local.run('try1')
            called.assert_called_once_with('try1')
        self.assertEqual(self.state()['status'], 'launched')
        self.assertEqual(self.state()['worker_pid'], 321)


if __name__ == '__main__':
    unittest.main()
