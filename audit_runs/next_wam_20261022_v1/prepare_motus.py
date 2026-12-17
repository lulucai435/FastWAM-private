"""Download immutable public inference assets; no GPU and no shared-env edits."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
REVISIONS = {
    'motus-robotics/Motus_robotwin2': 'ab74bc214f7fc5952c85198e062c5f8bf1dc47a7',
    'Wan-AI/Wan2.2-TI2V-5B': '921dbaf3f1674a56f47e83fb80a34bac8a8f203e',
    'Qwen/Qwen3-VL-2B-Instruct': '89644892e4d85e24eaac8bacfd4f463576704203',
}
LARGE = [
    ('motus-robotics/Motus_robotwin2', 'mp_rank_00_model_states.pt', 'motus',
     '70bc1741b45db5e3eae86510ad3bb1bd1aef04f10b17d8c1ff4dbe099300eb65'),
    ('Wan-AI/Wan2.2-TI2V-5B', 'Wan2.2_VAE.pth', 'wan',
     '20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36'),
    ('Wan-AI/Wan2.2-TI2V-5B', 'models_t5_umt5-xxl-enc-bf16.pth', 'wan',
     '7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d'),
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fetch(item):
    repo, name, folder, expected = item
    local = ASSETS / folder / name
    if local.exists() and sha(local) == expected:
        print('ALREADY_VERIFIED', name, flush=True)
        return str(local), expected
    print('DOWNLOADING', repo, name, flush=True)
    path = hf_hub_download(repo, name, revision=REVISIONS[repo], local_dir=ASSETS / folder)
    digest = sha(path)
    if digest != expected:
        raise RuntimeError('Weight digest mismatch: ' + name)
    print('VERIFIED', name, flush=True)
    return str(path), digest


def main():
    ASSETS.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        large = list(pool.map(fetch, LARGE))
    for repo, folder, patterns in [
        ('motus-robotics/Motus_robotwin2', 'motus', ['config.json']),
        ('Wan-AI/Wan2.2-TI2V-5B', 'wan', ['config.json', 'google/umt5-xxl/*']),
        ('Qwen/Qwen3-VL-2B-Instruct', 'qwen', ['*.json', '*.txt']),
    ]:
        snapshot_download(repo, revision=REVISIONS[repo], local_dir=ASSETS / folder,
                          allow_patterns=patterns, max_workers=4)
    files = dict(large)
    for path in ASSETS.rglob('*'):
        if path.is_file() and '.cache' not in path.parts and str(path) not in files:
            files[str(path)] = sha(path)
    receipt = {'revisions': REVISIONS, 'files': files}
    (ASSETS / 'READY.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('ASSETS_READY', len(files), flush=True)


if __name__ == '__main__':
    main()
