"""CPU-only tests of sibling-directory archival and sealed resume prefix logic."""
import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import guard


class GuardTests(unittest.TestCase):
    def test_archive_and_finish_use_identical_sibling_path_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            audits = Path(temporary)
            recovery = audits / 'new/jobs/3/recovery'
            source = audits / 'old/runs/task/global60_cg/RUNTIME.json'
            source.parent.mkdir(parents=True)
            source.write_text('old runtime evidence')
            digest = guard.common.sha(source)
            inventory = {'partial_files': {str(source): digest}}
            with patch.object(guard, 'ARCHIVE_BASE', audits), patch.object(guard, 'RECOVERY', recovery):
                guard.archive_partial(inventory)
                self.assertEqual(guard.archive_path(source), recovery / 'archive/old/runs/task/global60_cg/RUNTIME.json')
                self.assertEqual(guard.common.sha(source), digest)
                source.write_text('next attempt runtime')
                guard.verify_archived_partials(inventory)
                guard.archive_path(source).write_text('damaged archive')
                with self.assertRaises(AssertionError):
                    guard.verify_archived_partials(inventory)

    def test_original_resume_accepts_17_and_preserves_prefix(self):
        tree = ast.parse((guard.ROOT / 'global60_resume.py').read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'verified_rows')
        namespace = dict(TASK='put_bottles_dustbin', METHOD='global60_cg', PRESERVED_PREFIX=16)
        row = dict(H=32, N=10, replan_steps=8, condition='demo_clean', instruction_type='unseen',
                   plans=[dict(budget=60, layer_calls=138)])
        values = [dict(row) for _ in range(17)] + [None] * 3
        namespace['legacy'] = SimpleNamespace(load_episode=lambda task, method, index: values[index])
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<sealed-verified-rows>', 'exec'), namespace)
        result = namespace['verified_rows'](20)
        self.assertEqual([i for i, value in enumerate(result) if value is None], [17, 18, 19])
        self.assertEqual(len([value for value in result if value is not None]), 17)
        values[15] = None
        with self.assertRaises(AssertionError):
            namespace['verified_rows'](20)


if __name__ == '__main__':
    unittest.main()
