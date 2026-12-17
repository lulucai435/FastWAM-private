"""Read-only environment replay diagnostic; no policy inference or canonical writes."""
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

ROOT = Path('/data/code/FastWAM/audit_runs/b_shared_closed_loop_20261011_v2')
OUT = ROOT / 'debug_libero_resume' / 'a3'
OUT.mkdir(parents=True, exist_ok=True)

def restore(state):
    def tuples(v):
        return tuple(tuples(x) for x in v) if isinstance(v, (list, tuple)) else v
    random.setstate(tuples(state['python']))
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(torch.tensor(state['torch'], dtype=torch.uint8))

def digest(x):
    x = torch.as_tensor(x).detach().cpu().contiguous()
    return hashlib.sha256(str((str(x.dtype), tuple(x.shape))).encode() + x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
suite = benchmark.get_benchmark_dict()['libero_spatial']()
task = suite.get_task(4)
states = torch.load(Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file, weights_only=False)
base = ROOT / 'pairs/standard/libero/libero_spatial/4'
results = []
for index in range(16):
    for repetition in range(1):
        if index == 0: env = OffScreenRenderEnv(
            bddl_file_name=str(Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file),
            camera_heights=256, camera_widths=256)
        if index == 0: env.seed(42)
        pair = json.loads((base / f'{index:04d}.rng.json').read_text())
        assert digest(states[index]) == pair['initial_state_sha']
        restore(pair['rng'])
        env.reset()
        obs = env.set_init_state(states[index])
        values = {k: np.asarray(v) for k, v in obs.items() if isinstance(v, (np.ndarray, int, float))}
        actual = {k: digest(v) for k, v in values.items()}
        expected = json.loads((base / f'{index:04d}.obs.json').read_text())
        changed = [k for k in sorted(set(actual) | set(expected)) if actual.get(k) != expected.get(k)]
        row = {'episode': index, 'repetition': repetition, 'mismatched_keys': changed, 'hashes': actual}
        results.append(row)
        np.savez_compressed(OUT / f'{index:04d}_{repetition}.npz', **values)
        print(json.dumps({'episode': index, 'repetition': repetition, 'mismatched_keys': changed}), flush=True)
        if index == 15: env.close()
(OUT / 'RESULTS.json').write_text(json.dumps(results, indent=2) + '\n')
