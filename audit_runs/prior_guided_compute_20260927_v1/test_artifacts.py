import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from artifacts import read, save, save_state, sha, verify_state
from collect_compute import raw_state, load_config, validate_plan
from test_sweep import SyntheticModel
from sweep import run_state_sweep


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.previous = torch.arange(224).reshape(32, 7).float() / 100
        self.epsilon = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42))[0]
        self.entry = dict(id=0, key=['synthetic', 0, 0, 1], previous={'sha256': 'old'},
            current={'sha256': 'current'}, prior_normalized_16x7=self.previous[16:].tolist())
        self.result = run_state_sweep(SyntheticModel(), previous_action=self.previous, epsilon=self.epsilon,
            conditioning=dict(prompt='SYNTHETIC', input_image=torch.zeros((1, 3, 16, 16))),
            sigma_shift=5., compiled=False)

    def verify(self, root, row):
        return verify_state(root, self.entry, row, 'catalog', 'source', 5.)

    def test_roundtrip_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            row = save_state(root, self.entry, self.result, 'catalog', 'source')
            np.testing.assert_array_equal(self.verify(root, row), self.result['errors'])
            with self.assertRaises(FileExistsError):
                save_state(root, self.entry, self.result, 'catalog', 'source')

    def test_raw_array_corruptions_even_with_updated_hashes(self):
        for array in ('actions', 'errors', 'initial_states', 'first_network_inputs', 'epsilon'):
            result = copy.deepcopy(self.result)
            result[array].flat[0] += .1
            with self.subTest(array=array), tempfile.TemporaryDirectory() as root:
                row = save_state(root, self.entry, result, 'catalog', 'source')
                with self.assertRaises((AssertionError, ValueError)):
                    self.verify(root, row)

    def test_identity_count_and_schedule_corruptions(self):
        for field, value in [('N', 10), ('observed_nfe', 55), ('start_sigma', 1.),
                             ('sigma_shift', 1.), ('timesteps', [900.]),
                             ('conditioning_signature', {'prompt': 'changed'})]:
            result = copy.deepcopy(self.result)
            result['traces'][0][field] = value
            with self.subTest(field=field), tempfile.TemporaryDirectory() as root:
                row = save_state(root, self.entry, result, 'catalog', 'source')
                with self.assertRaises((AssertionError, ValueError)):
                    self.verify(root, row)

    def test_wrong_inventory_and_modified_file_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            row = save_state(root, self.entry, self.result, 'catalog', 'source')
            with self.assertRaises(ValueError):
                self.verify(root, dict(row, id=1))
            path = Path(root) / row['directory'] / 'COMPLETE.json'
            record = read(path)
            record['key'][-1] = 2
            save(path, record)
            with self.assertRaises(ValueError):
                self.verify(root, row)

    def test_original_raw_input_loader(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            old, new = root / 'old.npz', root / 'new.npz'
            np.savez(old, normalized_action=self.previous.numpy())
            np.savez(new, initial_noise=self.epsilon.numpy(), normalized_proprio=np.zeros((1, 8), np.float32),
                     frames_image=np.zeros((2, 16, 16, 3), np.uint8),
                     frames_wrist_image=np.zeros((2, 16, 16, 3), np.uint8))
            entry = dict(self.entry, previous=dict(file=str(old), sha256=sha(old)),
                         current=dict(file=str(new), sha256=sha(new)))
            images, proprio, previous, epsilon = raw_state(entry)
            self.assertEqual(proprio.shape, (1, 8))
            self.assertEqual(images['image'].shape, (16, 16, 3))
            np.testing.assert_array_equal(previous, self.previous.numpy())
            np.testing.assert_array_equal(epsilon, self.epsilon.numpy())
            entry['prior_normalized_16x7'] = np.zeros((16, 7)).tolist()
            with self.assertRaises(AssertionError):
                raw_state(entry)

    def test_unconfirmed_schedule_stops_before_model_import(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'plan.json'
            save(path, dict(schedule_confirmed=False, sigma_shift=5.))
            with self.assertRaisesRegex(ValueError, 'user-confirmed'):
                validate_plan(path)

    def test_saved_config_resolves_without_hydra_now(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            path = root / 'config.json'
            path.write_text(json.dumps(dict(output_dir='${now:%Y%m%d}',
                EVALUATION=dict(output_dir='${output_dir}'), FUTURE_PRIOR=dict(enabled=True),
                model=dict(unchanged=123))))
            cfg = load_config(path, root / 'new')
            self.assertEqual(cfg.output_dir, str(root / 'new'))
            self.assertEqual(cfg.EVALUATION.output_dir, str(root / 'new'))
            self.assertFalse(cfg.FUTURE_PRIOR.enabled)
            self.assertEqual(cfg.model.unchanged, 123)


if __name__ == '__main__':
    unittest.main()
