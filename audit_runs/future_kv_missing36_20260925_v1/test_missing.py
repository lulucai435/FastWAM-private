"""Static scope tests: no overlap replay and no old action/KV equivalence gates."""
import ast
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


class MissingScope(unittest.TestCase):
    def test_extraction_loop_only_missing(self):
        source = (HERE / 'extract_missing.py').read_text()
        self.assertIn("for state in selection['missing']:", source)
        self.assertNotIn("selection['controls']", source)

    def test_no_old_output_reads(self):
        tree = ast.parse((HERE / 'extract_missing.py').read_text())
        forbidden = {'replayed_action', 'future'}
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'old':
                self.assertNotIn(getattr(node.slice, 'value', None), forbidden)

    def test_finite_budget_and_mount(self):
        source = (HERE / 'run.sh').read_text()
        self.assertIn('3600 bash', source)
        self.assertIn('test -d /share/L202500128/ckpt/FastWAM', source)
        self.assertIn('test ! -e', source)

    def test_counts_are_incremented(self):
        source = (HERE / 'extract_missing.py').read_text()
        self.assertIn("counts['measured_calls'] += 1", source)
        self.assertIn('completed_action_nfe=390', source)
        self.assertIn('original_action_exact_equal=None', source)
        self.assertIn('original_future1_exact_equal=None', source)


if __name__ == '__main__':
    unittest.main()
