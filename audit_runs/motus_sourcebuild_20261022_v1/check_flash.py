"""Validate the exact FA2 varlen API before loading Motus weights."""
import json
import platform
import sys
from pathlib import Path

import torch

(Path(sys.argv[1])/'extension_environment.json').write_text(json.dumps(dict(
    libc=platform.libc_ver(), torch=torch.__version__,
    cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI), indent=2)+'\n')
import flash_attn
from flash_attn import flash_attn_varlen_func
from wan.modules import attention

assert attention.FLASH_ATTN_2_AVAILABLE
assert torch.cuda.is_available()
torch.manual_seed(42)
checks = []
for nq, nk in [(64, 64), (64, 256)]:
    q = torch.randn(nq, 24, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(nk, 24, 128, device='cuda', dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cq = torch.tensor([0, nq], device='cuda', dtype=torch.int32)
    ck = torch.tensor([0, nk], device='cuda', dtype=torch.int32)
    actual = flash_attn_varlen_func(q, k, v, cq, ck, nq, nk, dropout_p=0.0, causal=False)
    # FP32 reference, independent of PyTorch's fused attention backend.
    logits = q.float().transpose(0, 1) @ k.float().transpose(0, 1).transpose(1, 2)
    expected = ((logits / (128 ** 0.5)).softmax(-1) @ v.float().transpose(0, 1)).transpose(0, 1)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), expected, atol=0.01, rtol=0.03)
    native = attention.flash_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), version=2)
    torch.testing.assert_close(native[0].float(), expected, atol=0.01, rtol=0.03)
    checks.append(dict(nq=nq, nk=nk, max_abs_error=(actual.float()-expected).abs().max().item(),
                       native_wrapper_max_abs_error=(native[0].float()-expected).abs().max().item()))
torch.cuda.synchronize()
result = dict(flash_attn=flash_attn.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(0), checks=checks)
(Path(sys.argv[1])/'flash_preflight.json').write_text(json.dumps(result, indent=2)+'\n')
print('FLASH_ATTN_PREFLIGHT_OK', result, flush=True)
