"""Distinguish file absence, unreadable paths, and library load failures."""
import ctypes
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
data = dict(euid=os.geteuid(), capabilities=os.environ.get('NVIDIA_DRIVER_CAPABILITIES'),
            ld_library_path=os.environ.get('LD_LIBRARY_PATH'), directories={}, libraries={})
for directory in ('/lib/x86_64-linux-gnu', '/usr/lib/x86_64-linux-gnu',
                  '/usr/local/nvidia/lib', '/usr/local/nvidia/lib64',
                  '/usr/share/vulkan/icd.d', '/etc/vulkan/icd.d', '/dev'):
    try:
        with os.scandir(directory) as stream:
            entries = [item.name for item in stream if
                       ('nvidia' in item.name.lower() or 'libcuda' in item.name.lower()
                        or (directory.endswith('icd.d') and item.name.endswith('.json')))]
        data['directories'][directory] = dict(readable=True, matching_entries=sorted(entries))
    except OSError as error:
        data['directories'][directory] = dict(readable=False, errno=error.errno, error=str(error))
for name in ('libcuda.so.1', 'libnvidia-ml.so.1', 'libGLX_nvidia.so.0', 'libEGL_nvidia.so.0'):
    try:
        ctypes.CDLL(name)
        data['libraries'][name] = dict(loaded=True)
    except OSError as error:
        data['libraries'][name] = dict(loaded=False, errno=error.errno, error=str(error))
result = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=30)
data['nvidia_smi_L'] = dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
data['scope'] = 'Current GPU-enabled tool/container environment only; does not inspect or prove absence on the host filesystem. Shell capability variable is set before these child processes, not at container creation.'
(ROOT / 'VISIBILITY.json').write_text(json.dumps(data, indent=2)+'\n')
print(json.dumps(data, indent=2), flush=True)
