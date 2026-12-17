"""CPU-only fail-closed preflight receipt tests; fixtures stay in /tmp."""
from importlib.machinery import PathFinder
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import gpu_preflight as preflight
import run_common as common


class EvaluatorImportTests(unittest.TestCase):
    def test_script_import_path_and_process_state_restored(self):
        original_path, original_argv, original_cwd = sys.path[:], sys.argv[:], Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            simulator = root / 'robotwin_root'
            script = simulator / 'script'
            script.mkdir(parents=True)
            (script / 'test_render.py').write_text('# isolated CPU import fixture\n')
            config = root / 'config.json'

            def evaluator(script_path, run_name):
                self.assertEqual((script_path, run_name), ('script/eval_policy.py', '__main__'))
                self.assertEqual(sys.path[0], str(script))
                self.assertEqual(Path.cwd(), simulator)
                self.assertEqual(sys.argv, [script_path, '--config', str(config)])
                self.assertEqual(Path(PathFinder.find_spec('test_render', sys.path).origin), script / 'test_render.py')
                sys.path.append('./description/utils')
                raise SystemExit(0)

            with patch.object(preflight, 'ROOT', root), patch.object(preflight.runpy, 'run_path', side_effect=evaluator):
                with self.assertRaises(SystemExit) as caught:
                    preflight.run_evaluator(config)
                self.assertEqual(caught.exception.code, 0)
        self.assertEqual(sys.path, original_path)
        self.assertEqual(sys.argv, original_argv)
        self.assertEqual(Path.cwd(), original_cwd)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.addCleanup(patch.stopall)
        patch.object(preflight, 'ROOT', root).start()
        patch.object(preflight, 'OUTPUT', root / 'gpu_preflight').start()
        preflight.write(root / 'MANIFEST.json', {'fixture': 'CPU receipt test only'})
        self.identity = dict(method=preflight.METHOD, arm='qfixed_weighted_b138', budget='qfixed_weighted_b138',
                             layer_calls=138, mask_sha256='fixture-mask', schedules_sha256='fixture-source')
        patch.object(common, 'schedule_metadata', return_value=self.identity).start()
        self.probes = {}
        for probe, (task, episode) in preflight.PROBE_SCENES.items():
            out = preflight.OUTPUT / 'runs' / probe
            evidence = out / 'evidence.json'
            pair = out / 'pair.json'
            preflight.write(evidence, {'fixture': 'Not GPU execution evidence'})
            preflight.write(pair, {'scene_seed': 4300001})
            plans = [dict(self.identity, warmup_ms=warmup, warmup_gate_sha256='fixture-gate')
                     for warmup in (12., 0.)]
            graph = {kind: dict(capture_count=1, entries=1, cuda_graph_objects_verified=True,
                               allow_capture=False) for kind in ('action', 'video')}
            gate = dict(self.identity, passed=True, actual_eager_calls=138, eager_observed_positions=300,
                        compiled_replay_exact=True, compiled_eager=dict(max_abs=0., rmse_all32=0., rmse_first8=0.))
            receipt = dict(passed=True, probe=probe, method=preflight.METHOD,
                manifest_sha256=preflight.sha(root / 'MANIFEST.json'),
                preflight_source_sha256=preflight.sha(preflight.__file__), task=task,
                episode_id=episode, canonical_scene_verified=True, environment_policy_actions=0,
                formal_episode_written=False, same_input_two_inferences_exact=True, subprocess_exitcode=0,
                plans=plans, identity=self.identity, gate=gate,
                graph_after_first=graph, graph_after_second=graph, compiler_counters_after_first={},
                compiler_counters_after_second={}, evidence_files={str(evidence):preflight.sha(evidence)},
                pair_path=str(pair), pair_sha256=preflight.sha(pair), scene_seed=4300001)
            path = out / 'PASS.json'
            preflight.write(path, receipt)
            preflight.write(out / 'EXIT.json', {'returncode': 0})
            self.probes[probe] = dict(receipt_path=str(path), receipt_sha256=preflight.sha(path),
                                     exit_sha256=preflight.sha(out / 'EXIT.json'))
        self.publish_complete()

    def publish_complete(self):
        preflight.write(preflight.OUTPUT / 'COMPLETE.json', dict(passed=True, method=preflight.METHOD,
            probes=self.probes, manifest_sha256=preflight.sha(preflight.ROOT / 'MANIFEST.json'),
            preflight_source_sha256=preflight.sha(preflight.__file__)))

    def mutate_receipt(self, change):
        record = self.probes[preflight.PROBES[0]]
        path = Path(record['receipt_path'])
        receipt = preflight.read(path)
        change(receipt)
        preflight.write(path, receipt)
        record['receipt_sha256'] = preflight.sha(path)
        self.publish_complete()

    def test_complete_two_scene_receipt_and_import_are_cpu_only(self):
        self.assertTrue(preflight.check_complete()['passed'])
        command = ('import importlib.util,sys;'
            f's=importlib.util.spec_from_file_location("preflight",{preflight.__file__!r});'
            'm=importlib.util.module_from_spec(s);s.loader.exec_module(m);'
            'assert "torch" not in sys.modules; assert "numpy" not in sys.modules;'
            'assert callable(m.check_complete)')
        subprocess.run([sys.executable, '-B', '-c', command], check=True)

    def test_modified_evidence_is_rejected(self):
        evidence = preflight.OUTPUT / 'runs' / preflight.PROBES[0] / 'evidence.json'
        evidence.write_text('modified')
        with self.assertRaises(AssertionError):
            preflight.check_complete()

    def test_missing_second_scene_is_not_complete(self):
        self.probes.pop(preflight.PROBES[1])
        self.publish_complete()
        with self.assertRaises(AssertionError):
            preflight.check_complete()

    def test_wrong_call_count_rejected_even_with_updated_hash(self):
        self.mutate_receipt(lambda row: row['gate'].update(actual_eager_calls=137))
        with self.assertRaises(AssertionError):
            preflight.check_complete()

    def test_wrong_scene_or_source_identity_rejected(self):
        self.mutate_receipt(lambda row: row.update(task='open_laptop'))
        with self.assertRaises(AssertionError):
            preflight.check_complete()
        self.mutate_receipt(lambda row: row.update(task='adjust_bottle', identity=dict(self.identity, schedules_sha256='stale')))
        with self.assertRaises(AssertionError):
            preflight.check_complete()

    def test_compiled_eager_drift_rejected(self):
        self.mutate_receipt(lambda row: row['gate']['compiled_eager'].update(rmse_all32=.021))
        with self.assertRaises(AssertionError):
            preflight.check_complete()

    def test_child_abnormal_exit_cannot_pass(self):
        probe = preflight.PROBES[0]
        path = preflight.OUTPUT / 'runs' / probe / 'EXIT.json'
        preflight.write(path, {'returncode': -11})
        self.probes[probe]['exit_sha256'] = preflight.sha(path)
        self.publish_complete()
        with self.assertRaises(AssertionError):
            preflight.check_complete()


if __name__ == '__main__':
    unittest.main()
