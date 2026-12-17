"""Small stdlib checks; all telemetry fixtures are confined to temporary dirs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import resource_watch as watch


class ResourceWatchTests(unittest.TestCase):
    def test_cgroup_v2_namespaced_and_host_paths(self):
        ordinary = '1 0 0:1 / /sys/fs/cgroup ro - cgroup2 cgroup rw\n'
        self.assertEqual(watch.cgroup_directories('0::/pod/worker\n', ordinary),
                         [(2, Path('/sys/fs/cgroup/pod/worker'))])
        namespaced = '1 0 0:1 /kubepods/pod/worker /sys/fs/cgroup ro - cgroup2 cgroup rw\n'
        self.assertEqual(watch.cgroup_directories('0::/\n', namespaced),
                         [(2, Path('/sys/fs/cgroup'))])
        self.assertEqual(watch.cgroup_directories('0::/kubepods/pod/worker\n', namespaced),
                         [(2, Path('/sys/fs/cgroup'))])

    def test_cgroup_v1_memory_values_and_oom_counters(self):
        files = {
            '/proc/self/cgroup': '7:memory:/pod/worker\n',
            '/proc/self/mountinfo': '1 0 0:1 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n',
            '/sys/fs/cgroup/memory/pod/worker/memory.usage_in_bytes': '12345\n',
            '/sys/fs/cgroup/memory/pod/worker/memory.limit_in_bytes': '100000\n',
            '/sys/fs/cgroup/memory/pod/worker/memory.max_usage_in_bytes': '20000\n',
            '/sys/fs/cgroup/memory/pod/worker/memory.failcnt': '2\n',
            '/sys/fs/cgroup/memory/pod/worker/memory.oom_control': 'oom_kill_disable 0\nunder_oom 0\noom_kill 1\n',
        }
        with patch.object(watch, 'read_text', side_effect=lambda path: files.get(str(path))):
            row, = watch.cgroup_memory()
        self.assertEqual((row['version'], row['current_bytes'], row['max_bytes']), (1, 12345, 100000))
        self.assertEqual(row['events']['failcnt'], 2)
        self.assertEqual(row['events']['oom_control']['oom_kill'], 1)

    def test_live_process_tree_and_pid_reuse_guard(self):
        tree = watch.process_tree(os.getpid())
        self.assertTrue(tree['root_alive'])
        own = next(row for row in tree['processes'] if row['pid'] == tree['root_pid'])
        self.assertGreater(own['rss_bytes'], 0)
        self.assertEqual(tree['rss_sum_bytes'], sum(row['rss_bytes'] for row in tree['processes']))
        stale = watch.process_tree(os.getpid(), tree['root_start_ticks'] + 1)
        self.assertFalse(stale['root_alive'])
        self.assertEqual(stale['processes'], [])

    def test_signal_flushes_last_record_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'resource.jsonl'
            process = subprocess.Popen([sys.executable, '-B', str(Path(watch.__file__).resolve()),
                '--root-pid', str(os.getpid()), '--output', str(output), '--interval', '.05', '--max-seconds', '3'],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    if output.exists() and len(output.read_text().splitlines()) >= 2:
                        break
                    time.sleep(.02)
                self.assertTrue(output.exists())
                process.send_signal(signal.SIGTERM)
                _, stderr = process.communicate(timeout=2)
                self.assertEqual(process.returncode, 0, stderr)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(rows[0]['kind'], 'start')
            self.assertIn('sample', [row['kind'] for row in rows])
            self.assertEqual(rows[-2]['kind'], 'signal')
            self.assertEqual(rows[-1]['kind'], 'exit_received_signal')
            self.assertEqual(rows[-1]['received_signals'][0]['name'], 'SIGTERM')
            before = hashlib.sha256(output.read_bytes()).hexdigest()
            with self.assertRaises(FileExistsError):
                watch.run(os.getpid(), output, .01, .02)
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), before)

    def test_missing_root_ends_without_waiting(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'resource.jsonl'
            watch.run(99999999, output, .01, .02)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(rows[-1]['kind'], 'exit_root_process_exited')

    def test_wrapper_preserves_worker_failure_and_cleans_monitor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recovery, original = root / 'recovery', root / 'original'
            recovery.mkdir()
            original.mkdir()
            source = Path(watch.__file__).resolve().parent
            shutil.copyfile(source / 'resource_watch.py', recovery / 'resource_watch.py')
            (recovery / 'recover.py').write_text('import sys\nassert sys.argv[1:] == ["check"]\n')
            (original / 'worker.sh').write_text('#!/usr/bin/env bash\nsleep 0.1\nexit 7\n')
            wrapper = (source / 'worker.sh').read_text()
            wrapper = wrapper.replace('RECOVERY_ROOT=' + str(source), 'RECOVERY_ROOT=' + str(recovery))
            wrapper = wrapper.replace('ORIGINAL_ROOT=/data/code/FastWAM/audit_runs/weighted138_sr_20261104_v1',
                                      'ORIGINAL_ROOT=' + str(original))
            (recovery / 'worker.sh').write_text(wrapper)
            result = subprocess.run(['bash', str(recovery / 'worker.sh')], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 7, result.stderr)
            path, = (recovery / 'telemetry').glob('*.jsonl')
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertTrue(rows[0]['process_tree']['root_alive'])
            self.assertEqual(rows[-1]['kind'], 'exit_received_signal')
            self.assertEqual(rows[-1]['received_signals'][0]['name'], 'SIGTERM')


if __name__ == '__main__':
    unittest.main()
