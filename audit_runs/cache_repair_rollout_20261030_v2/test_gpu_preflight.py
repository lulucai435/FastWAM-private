"""CPU-only receipt integrity tests; no simulated GPU PASS is published."""
from importlib.machinery import PathFinder
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import gpu_preflight as preflight


class EvaluatorImportTests(unittest.TestCase):
    def test_real_test_render_requires_script_directory(self):
        simulator = preflight.ROOT / 'robotwin_root'
        paths = [str(preflight.ROOT), str(simulator)]
        self.assertIsNone(PathFinder.find_spec('test_render', paths))
        script = (simulator / 'script').resolve()
        spec = PathFinder.find_spec('test_render', [str(script), *paths])
        self.assertIsNotNone(spec)
        self.assertEqual(Path(spec.origin).resolve(), (script / 'test_render.py').resolve())

    def test_evaluator_restores_import_path_after_system_exit(self):
        original_path, original_argv, original_cwd = sys.path[:], sys.argv[:], Path.cwd()
        simulator = preflight.ROOT / 'robotwin_root'
        config = preflight.ROOT / 'gpu_preflight' / 'config.test.json'

        def evaluator(script_path, run_name):
            self.assertEqual((script_path, run_name), ('script/eval_policy.py', '__main__'))
            self.assertEqual(sys.path[0], str((simulator / 'script').resolve()))
            self.assertEqual(Path.cwd(), simulator)
            self.assertEqual(sys.argv, [script_path, '--config', str(config)])
            spec = PathFinder.find_spec('test_render', sys.path)
            self.assertIsNotNone(spec)
            self.assertEqual(Path(spec.origin).resolve(), (simulator / 'script/test_render.py').resolve())
            sys.path.append('./description/utils')
            raise SystemExit(0)

        with patch.object(preflight.runpy, 'run_path', side_effect=evaluator):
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
        pair = root / 'pair.json'
        preflight.write(pair, {'scene_seed': 4300001})
        self.arms = {}
        for method in preflight.METHODS:
            out = preflight.OUTPUT / 'runs' / method
            evidence = out / 'evidence.json'
            preflight.write(evidence, {'fixture': 'Not GPU execution evidence'})
            identity = dict(method=method, layer_calls=139 if method == 'restore1_cg' else 138,
                            mask_sha256='test-mask')
            plans = [dict(identity, warmup_ms=warmup, warmup_gate_sha256='test-gate')
                     for warmup in (12., 0.)]
            graph = {kind: dict(capture_count=1, entries=1, cuda_graph_objects_verified=True,
                               allow_capture=False) for kind in ('action', 'video')}
            receipt = dict(passed=True, method=method, manifest_sha256=preflight.sha(root / 'MANIFEST.json'),
                preflight_source_sha256=preflight.sha(preflight.__file__), task=preflight.TASK,
                episode_id=0, canonical_scene_verified=True, environment_policy_actions=0,
                formal_episode_written=False, same_input_two_inferences_exact=True, subprocess_exitcode=0,
                plans=plans, identity=identity, gate=dict(passed=True, actual_eager_calls=identity['layer_calls'],
                    eager_observed_positions=300, compiled_replay_exact=True, mask_sha256='test-mask'),
                graph_after_first=graph, graph_after_second=graph, compiler_counters_after_first={},
                compiler_counters_after_second={}, evidence_files={str(evidence):preflight.sha(evidence)},
                pair_path=str(pair), pair_sha256=preflight.sha(pair), scene_seed=4300001)
            path = out / 'PASS.json'
            preflight.write(path, receipt)
            preflight.write(out / 'EXIT.json', {'returncode': 0})
            self.arms[method] = dict(receipt_path=str(path), receipt_sha256=preflight.sha(path),
                                    exit_sha256=preflight.sha(out / 'EXIT.json'))
        self.publish_complete()

    def publish_complete(self):
        preflight.write(preflight.OUTPUT / 'COMPLETE.json', dict(passed=True, arms=self.arms,
            manifest_sha256=preflight.sha(preflight.ROOT / 'MANIFEST.json'),
            preflight_source_sha256=preflight.sha(preflight.__file__)))

    def test_complete_two_arm_receipt_checks_without_gpu_import(self):
        self.assertTrue(preflight.check_complete()['passed'])
        command = ('import importlib.util,sys;'
            f's=importlib.util.spec_from_file_location("preflight",{preflight.__file__!r});'
            'm=importlib.util.module_from_spec(s);s.loader.exec_module(m);'
            'assert "torch" not in sys.modules; assert "numpy" not in sys.modules;'
            'assert callable(m.check_complete)')
        subprocess.run([sys.executable, '-B', '-c', command], check=True)

    def test_modified_evidence_is_rejected(self):
        evidence = preflight.OUTPUT / 'runs' / preflight.METHODS[0] / 'evidence.json'
        evidence.write_text('modified')
        with self.assertRaises(AssertionError):
            preflight.check_complete()

    def test_missing_arm_is_not_a_complete_preflight(self):
        self.arms.pop(preflight.METHODS[1])
        self.publish_complete()
        with self.assertRaises(AssertionError):
            preflight.check_complete()

    def test_wrong_count_rejected_even_with_updated_receipt_digest(self):
        record = self.arms[preflight.METHODS[0]]
        path = Path(record['receipt_path'])
        receipt = preflight.read(path)
        receipt['gate']['actual_eager_calls'] = 138
        preflight.write(path, receipt)
        record['receipt_sha256'] = preflight.sha(path)
        self.publish_complete()
        with self.assertRaises(AssertionError):
            preflight.check_complete()

    def test_child_abnormal_exit_cannot_pass(self):
        method = preflight.METHODS[0]
        path = preflight.OUTPUT / 'runs' / method / 'EXIT.json'
        preflight.write(path, {'returncode': -11})
        self.arms[method]['exit_sha256'] = preflight.sha(path)
        self.publish_complete()
        with self.assertRaises(AssertionError):
            preflight.check_complete()


if __name__ == '__main__':
    unittest.main()
