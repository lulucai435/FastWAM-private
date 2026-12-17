"""Pinned initial observations and atomic outputs for world-only collection."""
import hashlib
import json
import os
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_npz(path, values):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def input_arrays(record):
    """Load only pre-action inputs; no source action/outcome field is needed."""
    import numpy as np
    assert sha(record['path']) == record['sha256'], record['path']
    with np.load(record['path'], allow_pickle=False) as source:
        required = {'input_image', 'proprio', 'prompt', 'seed'}
        assert required <= set(source.files), (record['path'], source.files)
        image = source['input_image'].copy()
        proprio = source['proprio'].copy()
        prompt = str(source['prompt'].item())
        seed = int(source['seed'].item())
    assert image.shape == (1, 3, 384, 320), image.shape
    assert proprio.size == 14, proprio.shape
    assert np.issubdtype(image.dtype, np.floating) and np.issubdtype(proprio.dtype, np.floating)
    assert np.isfinite(image).all() and np.isfinite(proprio).all()
    assert seed == 42, 'Match the frozen rollout model seed'
    digest = hashlib.sha256(image.tobytes() + proprio.tobytes() + prompt.encode()).hexdigest()
    if record.get('input_sha256') is not None:
        assert digest == record['input_sha256'], 'Saved initial model input changed'
    return image, proprio, prompt, seed, digest


def validated_receipt(folder, row, manifest_sha256, cases_sha256):
    """A resumed feature counts only if its inputs and output files still match."""
    folder = Path(folder)
    done = folder / 'COMPLETE.json'
    if not done.exists():
        return None
    receipt = read(done)
    assert receipt['state_id'] == row['state_id']
    assert receipt['scene_key'] == row['scene_key']
    assert receipt['manifest_sha256'] == manifest_sha256
    assert receipt['cases_sha256'] == cases_sha256
    assert receipt['input_file_sha256'] == row['current']['sha256'] == sha(row['current']['path'])
    assert sha(folder / 'FEATURES.npz') == receipt['features_sha256']
    assert sha(folder / 'METADATA.json') == receipt['metadata_sha256']
    assert sha(receipt['runtime_path']) == receipt['runtime_sha256']
    assert receipt['action_blocks'] == 0 and receipt['zero_action_blocks'] is True
    assert receipt['video_blocks'] == 30
    return receipt
