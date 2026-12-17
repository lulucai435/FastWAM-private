"""Small synthetic IO/analysis integration; provenance validation is mocked.

Production cohort validation remains strict at 772 states and is not bypassed
by any runtime option. This test creates no production-looking result artifact.
"""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from artifacts import read, save, save_state, sha
from definitions import signal_bins
from review_compute import review
from sweep import run_state_sweep
from test_sweep import SyntheticModel


class ReviewTests(unittest.TestCase):
    def test_complete_pipeline_on_synthetic_bundles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'raw'
            raw.mkdir()
            previous = torch.arange(224).reshape(32, 7).float() / 100
            epsilon = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
            result = run_state_sweep(SyntheticModel(), previous_action=previous, epsilon=epsilon,
                conditioning=dict(prompt='SYNTHETIC', input_image=torch.zeros((1, 3, 16, 16))),
                sigma_shift=5., compiled=False)
            scores = [1., 1.1, 1.2]
            edges, bins = signal_bins(scores)
            entries = [dict(id=i, key=['synthetic', 0, 0, i+1], previous=dict(sha256='old'),
                current=dict(sha256='new'), prior_normalized_16x7=previous[16:].tolist(),
                signal=scores[i], signal_bin=int(bins[i])) for i in range(3)]
            catalog = dict(entries=entries, signal_bin_edges=edges.tolist(), original_files={})
            save(raw / 'INPUTS.json', catalog)
            plan = dict(inputs_sha256=sha(raw / 'INPUTS.json'), source_manifest_sha256='synthetic', sigma_shift=5.)
            save(raw / 'RUN_PLAN.json', plan)
            runtime = dict(compiled=True, dtype='bfloat16', environment_steps=0, training_steps=0,
                inputs_sha256=plan['inputs_sha256'], source_manifest_sha256='synthetic',
                plan_sha256=sha(raw / 'RUN_PLAN.json'), gpu='SYNTHETIC CPU', torch=torch.__version__, cuda=None)
            save(raw / 'runtime.json', runtime)
            rows = [dict(save_state(raw, entry, result, plan['inputs_sha256'], 'synthetic'),
                         compile_graphs_delta=0) for entry in entries]
            save(raw / 'WARMUP.json', dict(completed_calls=3, metadata_nfe=30))
            complete = dict(states=rows, measured_nfe=165, warmup_nfe_metadata=30, completed_total_nfe=195,
                inputs_sha256=plan['inputs_sha256'], source_manifest_sha256='synthetic',
                runtime_sha256=sha(raw / 'runtime.json'), plan_sha256=sha(raw / 'RUN_PLAN.json'))
            save(raw / 'SWEEP_COMPLETE.json', complete)
            with patch('review_compute.validate_plan', return_value=(plan, catalog, root)):
                reviewed = review(raw, root / 'analysis')
                self.assertEqual(reviewed['states'], 3)
                self.assertEqual(reviewed['execution']['measured_nfe'], 165)
                self.assertTrue(read(root / 'analysis/NUMERICAL_REVIEW.json')['scientific_verdict_pending'])
                report = (root / 'analysis/RESULTS_DRAFT.md').read_text()
                self.assertIn('PENDING SCIENTIFIC REVIEW', report)
                self.assertIn('165 observed measured', report)
                self.assertEqual([r['N'] for r in read(root / 'analysis/EXAMPLE_TRACE.json')['candidates']], [2, 4, 10])
                with self.assertRaises(FileExistsError):
                    review(raw, root / 'analysis')
                incomplete = copy.deepcopy(complete)
                incomplete['states'].pop()
                save(raw / 'SWEEP_COMPLETE.json', incomplete)
                with self.assertRaisesRegex(ValueError, 'Incomplete sweep'):
                    review(raw, root / 'incomplete_analysis')
                self.assertFalse((root / 'incomplete_analysis').exists())


if __name__ == '__main__':
    unittest.main()
