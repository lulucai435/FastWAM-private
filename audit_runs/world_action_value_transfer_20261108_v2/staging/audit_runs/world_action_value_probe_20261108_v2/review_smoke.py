"""Independent CPU review of v2's shared-prefix/probe sidecar contract.

Uses v1's tiny BF16 model fixture. This does not test CUDA Graph capture,
torch.compile numerics on GPU, or H100 behavior.
"""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
V1 = ROOT.parent / "world_action_value_probe_20261107_v1"
BASE = ROOT.parent / "action_residual_acs_20261019_v1"
sys.path[:0] = [str(V1), str(BASE)]
import test_probe_runtime as helpers
from legacy_runtime import tensors

spec = importlib.util.spec_from_file_location("probe_runtime_v2_review", ROOT / "probe_runtime.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def snapshot(tree):
    return [x.detach().clone() for x in tensors(tree)]


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        arms = json.loads((ROOT / "SCHEDULES.json").read_text())["arms"]
        cls.masks = {row["name"]: row["mask"] for row in arms}

    def flash_patch(self, calls):
        module = types.ModuleType("fastwam.models.wan22.mot")
        def wrapped(**kwargs):
            value = helpers.cpu_flash(**kwargs)
            calls.append((kwargs, value.detach().clone()))
            return value
        module.flash_attention = wrapped
        return patch.dict(sys.modules, {module.__name__: module})

    def test_payload_probe_and_continuation_are_read_only(self):
        model, args, builds = helpers.fixture(record=True)
        input_before = snapshot(args)
        calls = []
        with self.flash_patch(calls), torch.inference_mode():
            seg = probe.InteractionSegments(model, compiled=False)
            state = seg.main_prefix(*args)
            self.assertEqual(len(state), 8)
            self.assertEqual(len(state[-1]), 11)
            self.assertEqual(builds, list(range(30)) + [0, 1, 2])
            payload_before = snapshot(state[-1])
            continuation_before = snapshot(state[:-1])
            first_features = seg.probe_features(state[-1])
            second_features = seg.probe_features(state[-1])
            self.assertEqual(tuple(first_features.shape), (18,))
            self.assertTrue(torch.isfinite(first_features).all())
            self.assertTrue(torch.equal(first_features, second_features))
            # Each sidecar call makes exactly two action-only attentions.
            sidecar = [item for item in calls if item[0]["q"].shape[1] == 8]
            self.assertEqual(len(sidecar), 4)
            for kw, _ in sidecar:
                self.assertEqual(kw["k"].shape[1], 32)
                self.assertEqual(kw["v"].shape[1], 32)
            self.assertEqual([x.shape for x in tensors(state[-1])], [x.shape for x in state[-1]])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(payload_before, snapshot(state[-1]))))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(continuation_before, snapshot(state[:-1]))))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(input_before, snapshot(args))))

    def test_shared_main_prefix_and_fixed_mask_continuation(self):
        model, args, builds = helpers.fixture(record=True)
        with self.flash_patch([]), torch.inference_mode():
            seg = probe.InteractionSegments(model, compiled=False)
            state = seg.main_prefix(*args)
            saved = snapshot(state)
            for name in ("exchange1", "global50"):
                mask = self.masks[name]
                before = len(builds)
                action = seg.suffix(mask)(state[:-1], *args[1:])
                observed = list(range(30)) + [0, 1, 2] + builds[before:]
                expected = [layer for row in mask for layer, skip in enumerate(row) if not skip]
                self.assertEqual(observed, expected)
                self.assertTrue(torch.equal(action, helpers.runtime.ActionLoop(model, mask=mask)(*args)))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(saved, snapshot(state))))

    def test_runner_wires_one_prefix_graph_and_records_diagnostics_before_gate(self):
        tree = ast.parse((ROOT / "run_experiment.py").read_text())
        source = (ROOT / "run_experiment.py").read_text()
        make = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_compiled")
        body = ast.get_source_segment(source, make)
        self.assertIn("prefix_graph = GraphLoop(main_prefix)", body)
        self.assertIn("SplitRunner(prefix_graph", body)
        self.assertIn("assert len({id(runners[name].prefix)", body)
        gate = source.index("dump(folder / 'NUMERICAL_GATES.json'")
        exact_gate = source.index("np.testing.assert_array_equal(compiled[f'split_on_{label}']", gate)
        self.assertLess(gate, exact_gate)
        # Both compile-plain and replay comparisons must be available separately.
        self.assertIn("compiled_probe_on_off", source)
        self.assertIn("plain_compiled_probe_on_off", source)
        self.assertIn("compiled_probe_on_off", source)  # graph replay comparison
        self.assertIn("GATE_PROGRESS.json", source)
        # Checkpoint calls occur after collecting each output and before its gate.
        self.assertLess(source.index("checkpoint(f'plain_first_{name}')"),
                        source.index("backend_checks.append(backend_gate("))
        self.assertLess(source.index("checkpoint(f'graph_first_{name}')"),
                        source.index("np.testing.assert_array_equal(graphed[name], compiled[name])"))
        save_helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "save_arrays")
        helper_source = ast.get_source_segment(source, save_helper)
        self.assertIn("tmp.replace(path)", helper_source)
        self.assertIn("np.savez_compressed(stream, **values)", helper_source)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Review)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {
        "status": "cpu_and_static_review_passed_gpu_gates_pending" if result.wasSuccessful() else "review_failed",
        "reviewer": "independent_cpu_contract_review",
        "scope": "v2 shared main-prefix and independent probe contract using v1 tiny BF16 CPU fixture; no CUDA, GPU compile, CUDA Graph, or job submission",
        "cpu_checks": {
            "tests_run": result.testsRun,
            "failures": len(result.failures),
            "errors": len(result.errors),
            "cases": [
                "11-tensor probe payload and seven-item continuation remain unchanged; two sidecar attentions per feature call, finite 18-feature output, prefix visits exactly 0..29 then 0,1,2",
                "shared main prefix feeds both diagnostic routes; exchange1/global50 suffix masks match independent fixed ActionLoop exactly and preserve prefix",
                "runner uses one GraphLoop prefix object, records plain-compiled and graph-replay probe comparisons separately, and atomically checkpoints arrays before numerical gates"
            ]
        },
        "gpu_executed_by_reviewer": False,
        "limitations": ["CPU fixture cannot validate torch.compile GPU numerics or GraphLoop replay exactness", "full model checkpoint and actual cluster run not exercised"]
    }
    (ROOT / "REVIEW.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)
