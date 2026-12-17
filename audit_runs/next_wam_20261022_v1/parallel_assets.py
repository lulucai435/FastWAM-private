"""Resume task-owned HF partial files using verified HTTP byte ranges."""
import concurrent.futures
import hashlib
import os
import shutil
import time
from pathlib import Path
import requests
from prepare_motus import ASSETS, LARGE, REVISIONS

SIZES = {'mp_rank_00_model_states.pt': 16046580367,
         'models_t5_umt5-xxl-enc-bf16.pth': 11361920418}


def main():
    plans, pieces = [], []
    for repo, name, folder, digest in LARGE:
        if name not in SIZES or (ASSETS / folder / name).exists():
            continue
        directory = ASSETS / folder
        matches = list((directory / '.cache/huggingface/download').glob('*.' + digest + '.incomplete'))
        assert len(matches) == 1
        prefix = matches[0]
        start = prefix.stat().st_size
        parts = directory / (name + '.ranges')
        parts.mkdir(exist_ok=True)
        plan = (directory / name, prefix, digest, [])
        for begin in range(start, SIZES[name], 128 * 1024 * 1024):
            end = min(begin + 128 * 1024 * 1024, SIZES[name]) - 1
            path = parts / f'{begin}-{end}'
            url = f'https://huggingface.co/{repo}/resolve/{REVISIONS[repo]}/{name}'
            item = (url, begin, end, SIZES[name], path)
            pieces.append(item)
            plan[3].append(path)
        plans.append(plan)
        print('RESUME', name, 'existing prefix bytes', start, 'range_count', len(plan[3]), flush=True)

    def fetch(item):
        url, begin, end, total, path = item
        if path.exists() and path.stat().st_size == end - begin + 1:
            return
        for attempt in range(3):
            try:
                # A unique query prevents proxies from confusing different ranges.
                with requests.get(url + f'?download=true&range_start={begin}',
                                  headers={'Range': f'bytes={begin}-{end}'},
                                  stream=True, timeout=(30, 90)) as response:
                    assert response.status_code == 206, response.status_code
                    assert response.headers['Content-Range'] == f'bytes {begin}-{end}/{total}'
                    temp = path.with_suffix('.tmp')
                    with temp.open('wb') as f:
                        for block in response.iter_content(1024 * 1024):
                            f.write(block)
                    assert temp.stat().st_size == end - begin + 1
                    temp.replace(path)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        for index, _ in enumerate(pool.map(fetch, pieces)):
            if index % 10 == 0:
                print('RANGES_COMPLETE', index + 1, '/', len(pieces), flush=True)
    for target, prefix, digest, paths in plans:
        h = hashlib.sha256()
        temp = target.with_suffix(target.suffix + '.assembled')
        with temp.open('wb') as out:
            for source in [prefix] + paths:
                with source.open('rb') as f:
                    for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                        h.update(block)
                        out.write(block)
        assert h.hexdigest() == digest, target
        temp.replace(target)
        print('FULL_SHA256_VERIFIED', target.name, flush=True)
        for path in paths:
            path.unlink()
    print('PARALLEL_ASSETS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
