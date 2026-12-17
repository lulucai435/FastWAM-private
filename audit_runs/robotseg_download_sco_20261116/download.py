"""Resume one private Baidu download onto AFS and verify before publication."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import zipfile

ROOT = Path(__file__).resolve().parent
DEST = Path('/data/code/FastWAM')
SIZES = {'test': 744543168, 'train': 21825384863}


def main():
    split = sys.argv[1]
    expected = SIZES[split]
    run = ROOT / split
    run.mkdir(exist_ok=True)
    lock = (run / 'download.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    final = DEST / (split + '.zip')
    partial = DEST / (split + '.zip.part')
    started = time.monotonic()
    initial = partial.stat().st_size if partial.exists() else 0
    done = threading.Event()

    def status(state):
        path = final if final.exists() else partial
        size = path.stat().st_size if path.exists() else 0
        record = dict(state=state, file=str(final), bytes=size,
                      expected_bytes=expected, timestamp=time.time(),
                      bytes_per_second=max(0, size-initial) / max(1, time.monotonic()-started))
        tmp = run / 'status.json.tmp'
        tmp.write_text(json.dumps(record, indent=2) + '\n')
        tmp.replace(run / 'status.json')
        print(json.dumps(record), flush=True)

    def monitor():
        while not done.wait(60):
            status('downloading')

    def verify(path):
        if path.stat().st_size != expected:
            raise RuntimeError('Archive size mismatch')
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise RuntimeError('Archive CRC check failed')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        (run / 'sha256.txt').write_text(digest.hexdigest() + '  ' + final.name + '\n')

    if final.exists():
        verify(final)
        status('complete')
        return

    for name in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(name, None)
    with tempfile.TemporaryDirectory(prefix='robotseg-bypy-') as config:
        os.chmod(config, 0o700)
        token = Path(config) / 'bypy.json'
        private_token = Path('/data/.robotseg-bypy-private') / split / 'bypy.json'
        shutil.copyfile(private_token, token)
        token.chmod(0o600)
        # Prevent an interactive authorization prompt if authorization expires.
        import builtins
        builtins.input = lambda *args: (_ for _ in ()).throw(RuntimeError('Authorization required'))
        from bypy import ByPy

        def safe_error(self, error, *args, **kwargs):
            print('NETWORK_ERROR ' + type(error).__name__, flush=True)

        ByPy._dump_exception = safe_error
        client = ByPy(configdir=config, retry=5, timeout=60, dl_chunk_size=1024*1024,
                      resumedl_revertcount=1, ondup='O', verbose=0, debug=False)
        result = client.get_file_info(split + '.zip')
        if result != 0 or int(client._remote_json['size']) != expected:
            raise RuntimeError('Remote archive metadata does not match expected dataset')
        status('downloading')
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            result = client.download(split + '.zip', str(partial))
        finally:
            done.set()
            thread.join()
        if result != 0:
            status('failed')
            raise RuntimeError('Download failed with code ' + str(result))
        status('verifying')
        verify(partial)
        partial.replace(final)
        status('complete')
        private_token.unlink(missing_ok=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # Exceptions from HTTP clients may contain authenticated URLs.
        print('WORKER_FAILED ' + type(error).__name__, flush=True)
        sys.exit(1)
