"""Durable per-state bundles and CPU revalidation, with no model inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from definitions import action_errors, prior_initialization
from sweep import tensor_hash


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify_manifest(root, manifest_sha256):
    root = Path(root)
    path = root / 'SOURCE_MANIFEST.json'
    if sha(path) != manifest_sha256:
        raise ValueError('Source manifest hash mismatch')
    manifest = read(path)
    for row in manifest['files']:
        relative = Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts or sha(root / relative) != row['sha256']:
            raise ValueError(f'Invalid source entry: {relative}')
    return manifest


def save_state(root, entry, result, inputs_sha256, source_sha256):
    directory = Path(root) / f"state{entry['id']:05d}"
    directory.mkdir(exist_ok=False)
    arrays = ('actions', 'errors', 'initial_states', 'first_network_inputs', 'epsilon')
    with (directory / 'arrays.npz').open('xb') as stream:
        np.savez_compressed(stream, **{key: result[key] for key in arrays})
    metadata = dict(schema='prior-guided-state-v1', id=entry['id'], key=entry['key'],
        inputs_sha256=inputs_sha256, source_sha256=source_sha256,
        previous_sha256=entry['previous']['sha256'], current_sha256=entry['current']['sha256'],
        arrays_sha256=sha(directory / 'arrays.npz'), observed_nfe=result['observed_nfe'], traces=result['traces'])
    save(directory / 'COMPLETE.json', metadata)  # Last: an incomplete directory is never a complete state.
    return dict(id=entry['id'], key=entry['key'], directory=directory.name,
                complete_sha256=sha(directory / 'COMPLETE.json'))


def verify_state(root, entry, inventory, inputs_sha256, source_sha256, sigma_shift):
    expected_dir = f"state{entry['id']:05d}"
    if inventory['directory'] != expected_dir or inventory['id'] != entry['id'] or inventory['key'] != entry['key']:
        raise ValueError('Wrong state inventory identity')
    directory = Path(root) / expected_dir
    if sha(directory / 'COMPLETE.json') != inventory['complete_sha256']:
        raise ValueError('State completion hash mismatch')
    metadata = read(directory / 'COMPLETE.json')
    for key, expected in dict(schema='prior-guided-state-v1', id=entry['id'], key=entry['key'],
        inputs_sha256=inputs_sha256, source_sha256=source_sha256,
        previous_sha256=entry['previous']['sha256'], current_sha256=entry['current']['sha256'],
        observed_nfe=55).items():
        if metadata[key] != expected:
            raise ValueError(f'State metadata mismatch: {key}')
    if sha(directory / 'arrays.npz') != metadata['arrays_sha256']:
        raise ValueError('State array hash mismatch')
    with np.load(directory / 'arrays.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    shapes = dict(actions=(10, 32, 7), errors=(10,), initial_states=(10, 32, 7),
                  first_network_inputs=(10, 32, 7), epsilon=(32, 7))
    if set(arrays) != set(shapes):
        raise ValueError('Unexpected state arrays')
    for name, shape in shapes.items():
        if arrays[name].shape != shape or arrays[name].dtype != np.float32 or not np.isfinite(arrays[name]).all():
            raise ValueError(f'Invalid array: {name}')
    epsilon = torch.randn((1, 32, 7), generator=torch.Generator().manual_seed(42), dtype=torch.float32)[0]
    np.testing.assert_array_equal(arrays['epsilon'], epsilon.numpy())
    previous = np.zeros((32, 7), dtype=np.float32)
    previous[16:] = np.asarray(entry['prior_normalized_16x7'], dtype=np.float32)
    expected_initial = np.stack([prior_initialization(previous, epsilon.numpy(), n) for n in range(1, 11)])
    np.testing.assert_array_equal(arrays['initial_states'], expected_initial)
    traces = metadata['traces']
    if len(traces) != 10:
        raise ValueError('Need all ten candidate traces')
    signature = traces[0]['conditioning_signature']
    for n, trace in enumerate(traces, 1):
        for key, expected in dict(N=n, observed_nfe=n, metadata_nfe=n, start_sigma=n/10.,
            sigma_shift=float(sigma_shift), dtype='torch.bfloat16', num_train_timesteps=1000,
            conditioning_signature=signature, initial_noise_sha256=tensor_hash(epsilon)).items():
            if trace[key] != expected:
                raise ValueError(f'Candidate N={n} mismatch: {key}')
        first = torch.from_numpy(expected_initial[n-1]).to(torch.bfloat16).float().numpy()
        np.testing.assert_array_equal(arrays['first_network_inputs'][n-1], first)
        start_u = (n/10.) / (sigma_shift - (sigma_shift-1.)*(n/10.))
        base = np.linspace(start_u, 0., n+1)
        ideal = sigma_shift * base / (1. + (sigma_shift-1.)*base)
        np.testing.assert_allclose(trace['ideal_sigma_nodes'], ideal, rtol=1e-12, atol=1e-12)
        t, delta = np.asarray(trace['timesteps']), np.asarray(trace['deltas'])
        if t.shape != (n,) or delta.shape != (n,) or not np.isfinite(t).all() or not np.isfinite(delta).all():
            raise ValueError('Invalid schedule array')
        # Independent float64 reference, allowing BF16 rounding. Runtime performs
        # an additional exact check against the actual device schedule constructor.
        np.testing.assert_allclose(t/1000., ideal[:-1], rtol=.004, atol=1e-7)
        np.testing.assert_allclose(delta, np.diff(ideal), rtol=.004, atol=1e-7)
        if not (delta < 0).all() or not (np.diff(t) < 0).all():
            raise ValueError('Invalid schedule direction')
        np.testing.assert_allclose(trace['effective_delta_sum'], delta.sum(), rtol=0, atol=1e-12)
    errors = action_errors(arrays['actions'])
    np.testing.assert_array_equal(arrays['errors'], errors)
    # Separate float64 direct formula checks the float32 reduction without
    # replacing the specified float32 oracle errors.
    direct = np.array([np.sqrt(np.mean((action[:16].astype(np.float64) -
        arrays['actions'][9, :16].astype(np.float64)) ** 2)) for action in arrays['actions']])
    np.testing.assert_allclose(errors, direct, rtol=2e-6, atol=1e-8)
    return errors
