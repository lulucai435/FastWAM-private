#!/usr/bin/env python3
"""Read-only gate matching the v2 worker's CUDA and dependency-overlay setup."""
import os
from pathlib import Path
import sys

import numpy as np
import torch

root = Path('/data/code/FastWAM')
expected_cudnn = root / '.venv/lib/python3.10/site-packages/nvidia/cudnn/lib'
ld_paths = [Path(p) for p in os.environ.get('LD_LIBRARY_PATH', '').split(':') if p]
python_paths = [Path(p) for p in os.environ.get('PYTHONPATH', '').split(':') if p]
deps = root / 'data/robotwin_h64_assets'
expected_overlays = [deps / 'runtime_numpy126_v1', deps / 'runtime_extra_deps_v1',
                     deps / 'runtime_deps_v1/rmbench_eval_deps']
print({"python": sys.version.split()[0], "torch": torch.__version__,
       "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
       "device_count": torch.cuda.device_count(), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__,
       "numpy_path": np.__file__, "cudnn_library_path_present": str(expected_cudnn) in os.environ.get('LD_LIBRARY_PATH', '').split(':'),
       "dependency_overlays": [str(p) for p in expected_overlays]})
assert ld_paths and ld_paths[0] == expected_cudnn, "worker cuDNN library path must be first"
assert len(ld_paths) >= 3 and str(ld_paths[1]) == "/lib/x86_64-linux-gnu" and str(ld_paths[2]) == "/usr/lib/x86_64-linux-gnu", "host driver libraries must immediately follow cuDNN and precede compatibility paths"
assert all(p.exists() and str(p) in os.environ.get('PYTHONPATH', '').split(':') for p in expected_overlays), "worker dependency overlays missing"
assert all(str(p) in [str(q) for q in python_paths] for p in expected_overlays)
assert np.__version__.startswith('1.26.'), "worker numpy126 overlay is not active"
assert torch.cuda.is_available(), "CUDA unavailable (check host libcuda path)"
assert torch.cuda.device_count() == 1, "Frozen smoke requires exactly one GPU"
assert "H100" in torch.cuda.get_device_name(0), "Frozen smoke is gated to H100"
assert torch.backends.cudnn.version() == 90701, "Frozen smoke requires cuDNN 9.7.1"
