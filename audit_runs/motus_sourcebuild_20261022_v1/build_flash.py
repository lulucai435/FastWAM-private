"""Build the pinned, unmodified FA2 source against this worker's system libraries."""
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


def capture(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def main():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert torch.__version__ == '2.7.1+cu128'
    assert torch._C._GLIBCXX_USE_CXX11_ABI
    major, minor = torch.cuda.get_device_capability(0)
    assert major in (8, 9), f'Unvalidated GPU architecture: {major}.{minor}'
    cuda = next((p for p in [Path('/usr/local/cuda'), Path('/usr/local/cuda-12.6'),
                            Path('/usr/local/cuda-12.8')] if (p / 'bin/nvcc').is_file()), None)
    assert cuda is not None, 'CUDA development toolkit (nvcc) is required'
    assert Path('/usr/bin/g++').is_file()
    assert shutil.which('ninja')
    source = json.loads((ROOT / 'SOURCE.json').read_text())
    archive = ROOT / source['filename']
    assert digest(archive) == source['digests']['sha256']
    env = os.environ.copy()
    settings = dict(CUDA_HOME=str(cuda), CC='/usr/bin/gcc', CXX='/usr/bin/g++',
                    FLASH_ATTENTION_FORCE_BUILD='TRUE', FLASH_ATTN_CUDA_ARCHS=str(major * 10),
                    MAX_JOBS='4', NVCC_THREADS='2', PIP_NO_INDEX='1',
                    PIP_DISABLE_PIP_VERSION_CHECK='1')
    env.update(settings)
    env['PATH'] = str(cuda / 'bin') + ':' + env['PATH']
    work = Path(tempfile.mkdtemp(prefix='motus-fa2-build-'))
    receipt = dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   source_sha256=source['digests']['sha256'], source_modified=False,
                   libc=platform.libc_ver(), torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0), capability=[major, minor],
                   gcc=capture(['/usr/bin/g++', '--version']),
                   nvcc=capture([str(cuda / 'bin/nvcc'), '--version']), settings=settings,
                   temporary_build_directory=str(work), build_timeout_seconds=7200)
    save('build_environment.json', receipt)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            assert not member.name.startswith('/') and '..' not in Path(member.name).parts
            assert not member.issym() and not member.islnk()
        tar.extractall(work)
    src = work / 'flash_attn-2.7.4.post1'
    assert (src / 'csrc/cutlass/include/cutlass/cutlass.h').is_file()
    wheels = OUT / 'wheels'
    wheels.mkdir()
    started = time.monotonic()
    save('build_status.json', dict(stage='compiling', complete=False))
    print('FLASH_SOURCE_BUILD_STARTED', settings, flush=True)
    with (OUT / 'build.log').open('w') as log:
        subprocess.run([sys.executable, 'setup.py', 'bdist_wheel', '--dist-dir', str(wheels)],
                       cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=7200)
    wheel, = wheels.glob('*.whl')
    deps = OUT / 'flash_deps'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--no-compile', '--target', str(deps), str(wheel)], env=env, check=True)
    extension, = deps.glob('flash_attn_2_cuda*.so')
    symbols = capture(['readelf', '--version-info', str(extension)])
    (OUT / 'extension_versions.txt').write_text(symbols + '\n')
    required = max(tuple(map(int, version.split('.'))) for version in
                   re.findall(r'\bGLIBC_([0-9.]+)', symbols))
    current = tuple(map(int, platform.libc_ver()[1].split('.')))
    assert required <= current, (required, current)
    env['PYTHONPATH'] = str(deps) + ':' + env.get('PYTHONPATH', '')
    imported = capture_with_env(env)
    receipt.update(wheel=str(wheel), wheel_sha256=digest(wheel),
                   extension_sha256=digest(extension), max_required_glibc=list(required),
                   import_check=imported, build_seconds=time.monotonic() - started)
    save('BUILD_COMPLETE.json', receipt)
    save('build_status.json', dict(stage='import_passed', complete=True,
                                   gpu_kernel_validation='pending'))
    print('FLASH_SOURCE_BUILD_COMPLETE', receipt['build_seconds'], imported, flush=True)
    shutil.rmtree(work)


def capture_with_env(env):
    return subprocess.check_output([sys.executable, '-c',
        'import torch, flash_attn, flash_attn_2_cuda; '
        'print(torch.__version__, flash_attn.__version__, flash_attn_2_cuda.__file__)'],
        text=True, env=env, stderr=subprocess.STDOUT).strip()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        save('build_status.json', dict(stage='failed', complete=False, error=repr(exc)))
        raise
