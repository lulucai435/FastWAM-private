"""Verify existing Wan/UMT5/VAE files against official HF/ModelScope metadata.

Read-only for model caches: never downloads or changes checkpoint files.
"""
import argparse
from fnmatch import fnmatch
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

from huggingface_hub import HfApi
import requests
from requests import RequestException


SOURCES = {
    "Wan-AI/Wan2.2-TI2V-5B": ["diffusion_pytorch_model*.safetensors"],
    "DiffSynth-Studio/Wan-Series-Converted-Safetensors": [
        "models_t5_umt5-xxl-enc-bf16.safetensors", "Wan2.2_VAE.safetensors"],
    "Wan-AI/Wan2.1-T2V-1.3B": ["google/umt5-xxl/*"],
}
MODELSCOPE_REPO = "DiffSynth-Studio/Wan-Series-Converted-Safetensors"


def modelscope_metadata(repo):
    url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files"
    response = requests.get(url, params={"Revision": "master", "Recursive": "true"}, timeout=60)
    response.raise_for_status()
    entries = response.json()["Data"]["Files"]
    siblings = [SimpleNamespace(
        rfilename=entry["Path"], size=entry["Size"],
        lfs=SimpleNamespace(sha256=entry["Sha256"]),
        file_revision=entry["Revision"],
    ) for entry in entries if entry["Path"] in SOURCES[repo]]
    if {entry.rfilename for entry in siblings} != set(SOURCES[repo]):
        raise ValueError("Official ModelScope response omitted required files")
    return SimpleNamespace(sha="master", siblings=siblings)


def official_metadata(api, repo, attempts=4):
    """Retry transient metadata failures without printing signed URLs."""
    for attempt in range(1, attempts + 1):
        try:
            if repo == MODELSCOPE_REPO:
                return modelscope_metadata(repo)
            return api.model_info(repo, files_metadata=True, timeout=60)
        except RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            print(f"Metadata attempt {attempt}/{attempts}: {repo}; "
                  f"{type(exc).__name__}; HTTP status={status}", flush=True)
            if status in (400, 401, 403, 404) or attempt == attempts:
                raise
            time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    results = []
    api = HfApi()
    # Resolve every source before expensive local hashing. A later API outage
    # must not discard hours of work hashing files from earlier repositories.
    metadata = {repo: official_metadata(api, repo) for repo in SOURCES}
    for repo, patterns in SOURCES.items():
        info = metadata[repo]
        entries = [entry for entry in info.siblings if any(fnmatch(entry.rfilename, pattern) for pattern in patterns)]
        if not entries:
            raise ValueError(f"No official files matched for {repo}")
        print(f"Verifying {repo}@{info.sha}: {len(entries)} files", flush=True)
        records = []
        for entry in entries:
            path = args.models / repo / entry.rfilename
            if path.stat().st_size != entry.size:
                raise ValueError(f"Size mismatch: {path}")
            sha = hashlib.sha256()
            git_sha = hashlib.sha1(f"blob {entry.size}\0".encode()) if not entry.lfs else None
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                    sha.update(block)
                    if git_sha is not None:
                        git_sha.update(block)
            if entry.lfs:
                assert sha.hexdigest() == entry.lfs.sha256, f"LFS checksum mismatch: {path}"
            else:
                assert git_sha.hexdigest() == entry.blob_id, f"Git blob checksum mismatch: {path}"
            records.append({"file": entry.rfilename, "path": str(path), "resolved_path": str(path.resolve()),
                            "size": entry.size, "sha256": sha.hexdigest(),
                            "file_revision": getattr(entry, "file_revision", info.sha)})
            print(f"Verified {entry.rfilename}: {entry.size} bytes", flush=True)
        results.append({"repo": repo, "revision": info.sha,
                        "provider": "modelscope" if repo == MODELSCOPE_REPO else "huggingface",
                        "files": records})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump({"status": "all_existing_pretrained_files_verified", "sources": results}, stream, indent=2)
        stream.write("\n")
    print("Existing pretrained files match official repositories; no weights changed.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except RequestException as exc:
        # Exception text can contain signed URLs; keep diagnostics non-secret.
        raise SystemExit(f"Metadata verification stopped: {type(exc).__name__}") from None
