#!/usr/bin/env python3
"""Read-only environment gate for the frozen H100 smoke; does not load weights."""
import sys
import torch

print({"python": sys.version.split()[0], "torch": torch.__version__,
       "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
       "device_count": torch.cuda.device_count(),
       "cudnn": torch.backends.cudnn.version()})
assert torch.cuda.is_available(), "CUDA unavailable (check driver and host libcuda path)"
assert torch.cuda.device_count() == 1, "Frozen smoke requires exactly one GPU"
assert "H100" in torch.cuda.get_device_name(0), "Frozen smoke is gated to H100"
assert torch.backends.cudnn.version() == 90701, "Frozen smoke requires cuDNN 9.7.1"
