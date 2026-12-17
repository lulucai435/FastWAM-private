"""CPU-only source, mask, pairing and execution-boundary checks."""
import copy
from importlib.machinery import PathFinder
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_common as common
import gpu_preflight


class FrozenScheduleTests(unittest.TestCase):
    def tearDown(self):
        common.schedule_record.cache_clear()

    def test_actual_frozen_mask_and_metadata_match_protocol(self):
        method = common.METHODS[0]
        arm = common.schedule_record(method)
        metadata = common.schedule_metadata(method)
        protocol = common.read(common.ROOT / 'PROTOCOL.json')
        local = common.read(common.ROOT / 'SCHEDULES.json')
        self.assertEqual(common.METHODS, ('qfixed_weighted_b138_cg',))
        self.assertEqual(arm['name'], 'qfixed_weighted_b138')
        self.assertEqual(300 - sum(map(sum, arm['mask'])), 138)
        self.assertEqual(arm['calls_per_step'], [30 - sum(row) for row in arm['mask']])
        self.assertEqual(metadata['mask_sha256'], protocol['candidate_mask_sha256'])
        self.assertEqual(metadata['schedules_sha256'], protocol['candidate_source_sha256'])
        self.assertEqual(local['arms'], [arm])
        self.assertEqual(local['source'], str(common.SCHEDULE_SOURCE))
        self.assertEqual(local['source_sha256'], metadata['schedules_sha256'])
        self.assertNotIn('source_nominal_budget', metadata)

    def test_schedule_copy_isolated_and_legacy_method_rejected(self):
        method = common.METHODS[0]
        original = common.fixed_schedule(method)
        changed = common.fixed_schedule(method)
        changed[2][0] = not changed[2][0]
        self.assertEqual(common.fixed_schedule(method), original)
        self.assertNotEqual(changed, original)
        for old in ('global50_cg', 'global60_cg', 'exchange1_cg', 'restore1_cg'):
            with self.subTest(method=old), self.assertRaises(AssertionError):
                common.fixed_schedule(old)

    def test_modified_source_rejected_before_accepting_mask(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'SCHEDULES.json'
            common.write(source, {'arms': []})
            common.write(source.parent / 'MANIFEST.json', {'files': {str(source): 'wrong-hash'}})
            common.schedule_record.cache_clear()
            with patch.object(common, 'SCHEDULE_SOURCE', source), self.assertRaises(AssertionError):
                common.schedule_record(common.METHODS[0])

    def test_supplied_different_mask_rejected(self):
        arm = copy.deepcopy(common.schedule_record(common.METHODS[0]))
        arm['mask'][2][0] = not arm['mask'][2][0]
        with self.assertRaises(AssertionError):
            common.fixed_schedule(common.METHODS[0], {'arms': [arm]})


class PairingAndExecutionTests(unittest.TestCase):
    def test_canonical_selection_boundaries_and_original_identity(self):
        protocol = common.read(common.ROOT / 'PROTOCOL.json')
        for task in protocol['tasks']:
            for index in (0, 9):
                row = common.canonical_pair(task, index)
                self.assertEqual(row['episode_id'], index)
                self.assertEqual(row, common.historical_common().canonical_pair(task, index))
            with self.assertRaises(AssertionError):
                common.canonical_pair(task, 10)
        with self.assertRaises(AssertionError):
            common.canonical_pair('not_a_selected_task', 0)

    def test_changed_pair_hash_is_rejected(self):
        task = common.read(common.ROOT / 'PROTOCOL.json')['tasks'][0]
        pins_path = common.ROOT / 'CANONICAL_SCENES.json'
        pins = copy.deepcopy(common.read(pins_path))
        pins['files'][str(common.pair_path(task, 0))] = 'wrong-hash'
        real_read = common.read
        with patch.object(common, 'read', side_effect=lambda path: pins if Path(path) == pins_path else real_read(path)):
            with self.assertRaises(AssertionError):
                common.canonical_pair(task, 0)

    def test_historical_control_paths_are_outside_new_outputs(self):
        task = common.read(common.ROOT / 'PROTOCOL.json')['tasks'][0]
        new = common.episode_path(task, common.METHODS[0], 0)
        self.assertTrue(new.is_relative_to(common.ROOT))
        for method, root in [('exchange1_cg', common.HISTORICAL), ('global50_cg', common.PARENT)]:
            old = common.episode_path(task, method, 0)
            self.assertTrue(old.is_relative_to(root))
            self.assertFalse(old.is_relative_to(common.ROOT))
            self.assertEqual(old, common.historical_common().episode_path(task, method, 0))
        with self.assertRaises(AssertionError):
            common.episode_path(task, 'global60_cg', 0)

    def test_shard_plan_scope_and_time_limits(self):
        protocol = common.read(common.ROOT / 'PROTOCOL.json')
        self.assertEqual(protocol['episode_ids'], list(range(10)))
        self.assertEqual(protocol['methods'], list(common.METHODS))
        self.assertEqual(protocol['comparison_methods'], list(common.COMPARISON_METHODS))
        self.assertEqual(protocol['expected_rollouts'], 120)
        self.assertEqual(protocol['task_method_timeout_seconds'], 7200)
        self.assertEqual(protocol['max_running_seconds'], 21600)
        self.assertEqual(protocol['automatic_platform_retries'], 0)
        self.assertEqual(set(protocol['shard_tasks']), {'0', '1', '2'})
        flattened = []
        for shard, tasks in protocol['shard_tasks'].items():
            plan = common.read(common.ROOT / 'jobs' / shard / 'plan.json')
            flattened.extend(tasks)
            self.assertEqual(len(tasks), 4)
            self.assertEqual(plan['tasks'], tasks)
            self.assertEqual(plan['methods'], list(common.METHODS))
            self.assertEqual(plan['episodes'], len(tasks) * protocol['episodes_per_task_method'])
            self.assertEqual(plan['episodes'], 40)
            self.assertEqual(plan['max_running_seconds'], 21600)
            self.assertEqual(plan['retries'], 0)
            self.assertEqual(plan['command'], f'timeout --signal=TERM --kill-after=60s 21600 bash {common.ROOT}/worker.sh {shard}')
        self.assertEqual(sorted(flattened), sorted(protocol['tasks']))
        self.assertEqual(len(set(flattened)), 12)
        self.assertEqual(gpu_preflight.PROBE_SCENES,
                         {'adjust_bottle_0': ('adjust_bottle', 0), 'open_laptop_0': ('open_laptop', 0)})

    def test_worker_runtime_resolution_has_no_new_module_shadowing(self):
        search = [common.ROOT, common.ROOT.parent / 'global_dynamic_cache_20261025_v1',
                  common.ROOT.parent / 'video_refresh_20261021_v1', common.BASE]
        expected = {'sr_adapter': common.ROOT / 'sr_adapter.py', 'run_common': common.ROOT / 'run_common.py',
                    'runtime': common.BASE / 'runtime.py', 'legacy_runtime': common.BASE / 'legacy_runtime.py',
                    'model_io': common.BASE / 'model_io.py', 'protocol': common.BASE / 'protocol.py',
                    'video_policy': search[2] / 'video_policy.py'}
        for name, path in expected.items():
            with self.subTest(module=name):
                self.assertEqual(Path(PathFinder.find_spec(name, list(map(str, search))).origin), path)


if __name__ == '__main__':
    unittest.main()
