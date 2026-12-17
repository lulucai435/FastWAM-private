"""CPU-only checks for durable resume and refusing modified evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evaluate
import pipeline
import test_selectors as selector_fixtures


class ResumeTests(unittest.TestCase):
    def test_completed_dataset_reuse_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / 'development_dataset'
            selector_fixtures.BudgetSelectorTests.dataset(dataset, [('train', [0, 1, 2], 2), ('validation', [0, 1, 2], 1)])
            source = root / 'original_receipt.json'
            source.write_text('{"complete":true}')
            meta = evaluate.read(dataset / 'DATASET.json')
            meta['source_hashes'] = {str(source): evaluate.sha(source)}
            evaluate.dump(dataset / 'DATASET.json', meta)
            self.assertTrue(pipeline.dataset_ready(dataset, ('train', 'validation')))
            source.write_text('{"complete":false}')
            with self.assertRaises(AssertionError):
                pipeline.dataset_ready(dataset, ('train', 'validation'))

    def test_partial_fit_is_preserved_and_completed_fit_is_verified(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(pipeline, 'ROOT', Path(folder)):
            root = Path(folder)
            fit = root / 'fit'
            fit.mkdir()
            partial = '{"partial":true}\n'
            (fit / 'FIT.json').write_text(partial)
            self.assertFalse(pipeline.fit_ready(fit))
            preserved = list((root / 'jobs/recovery').glob('partial_fit_*/FIT.json'))
            self.assertEqual(len(preserved), 1)
            self.assertEqual(preserved[0].read_text(), partial)
            dataset = root / 'development_dataset'
            selector_fixtures.BudgetSelectorTests.dataset(dataset, [('train', [0, 1, 2], 2), ('validation', [0, 1, 2], 1)])
            (root / 'SCHEDULES.json').write_text('{"fixture":true}\n')
            meta = evaluate.read(dataset / 'DATASET.json')
            meta['candidate_source_sha256'] = evaluate.sha(root / 'SCHEDULES.json')
            evaluate.dump(dataset / 'DATASET.json', meta)
            evaluate.fit_development(dataset, fit)
            self.assertTrue(pipeline.fit_ready(fit))
            with (fit / 'FIT.json').open('a') as stream:
                stream.write(' ')
            with self.assertRaises(ValueError):
                pipeline.fit_ready(fit)


if __name__ == '__main__':
    unittest.main()
