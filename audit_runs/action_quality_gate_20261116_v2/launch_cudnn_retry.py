"""Keep frozen worker/source intact while binding its matching cuDNN components.

The host-library-first CUDA803 fix exposed system cuDNN9.3, incompatible with
the frozen torch2.7.1/cuDNN9.7.1 model runtime. Explicit component preload keeps
host libcuda first and pins the already installed PyTorch-compatible cuDNN.
"""
import argparse
import os
from pathlib import Path
import subprocess
from run_common import ROOT, sha, write


def main(attempt):
    directory = ROOT.parents[1] / '.venv/lib/python3.10/site-packages/nvidia/cudnn/lib'
    libraries = sorted(directory.glob('libcudnn*.so.9'))
    if len(libraries) != 8:
        raise RuntimeError('Expected the complete eight cuDNN9.7.1 components')
    env = dict(os.environ)
    env['LD_PRELOAD'] = ':'.join(map(str, libraries)) + (':' + env['LD_PRELOAD'] if env.get('LD_PRELOAD') else '')
    write(ROOT / 'jobs' / (attempt + '_ENVIRONMENT.json'), dict(
        reason='System cuDNN9.3 takes precedence after host-libcuda path fix; preload installed matching cuDNN9.7.1',
        launcher_sha256=sha(__file__), collection_manifest_sha256=sha(ROOT / 'MANIFEST.json'),
        frozen_worker_unchanged=True, libraries={str(path): sha(path) for path in libraries},
        torch_expected='2.7.1+cu128', cudnn_expected=90701,
        validation='CUDA device initialization and GPU conv2d passed with this preload and host paths first'))
    subprocess.run([str(ROOT.parents[1] / '.venv/bin/python'), str(ROOT / 'launch_local.py'), attempt],
                   env=env, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('attempt')
    main(parser.parse_args().attempt)
