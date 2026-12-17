"""Stage pinned official RoboTwin inputs. No GPU allocation or training here."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import time

from huggingface_hub import HfApi, snapshot_download
from requests.exceptions import RequestException

DATA_REVISION = "aac262c35d02cc71b2f6ef670bd65fd9f2bb2547"
RELEASE_REVISION = "8eaceeb24c3cc92ff2a9c9a9d266a4941b836705"
SIMULATOR_ASSET_REVISION = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"


def download_with_retries(repo, kind, revision, target, patterns, max_attempts=12):
    """Resume existing HF partials; never force-delete them or retry integrity errors."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    for attempt in range(1, max_attempts + 1):
        try:
            snapshot_download(repo_id=repo, repo_type=kind, revision=revision,
                              local_dir=target, allow_patterns=patterns, max_workers=4)
            return HfApi().repo_info(repo, repo_type=kind, revision=revision, files_metadata=True)
        except RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            print(f"Network attempt {attempt}/{max_attempts} failed: {type(exc).__name__}; "
                  f"HTTP status={status}; existing download fragments retained", flush=True)
            if attempt == max_attempts or status in (400, 401, 404):
                raise
            time.sleep(30)


def write_manifest(path, manifest):
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulator-only", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=12)
    args = parser.parse_args()
    # HF's retry warnings contain long signed CDN URLs; emit only our sanitized
    # error type/status above. Successful file hashes remain visible below.
    logging.getLogger("huggingface_hub.file_download").setLevel(logging.ERROR)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "downloading", "sources": []}
    sources = (
        ("yuanty/fastwam", "model", RELEASE_REVISION, "release", [
            "robotwin_uncond_3cam_384.pt", "robotwin_uncond_3cam_384_dataset_stats.json"]),
        ("yuanty/robotwin2.0-fastwam", "dataset", DATA_REVISION, "dataset", [
            "robotwin2.0.tar.gz.part-*", "dataset_stats.json", "README.md"]),
    )
    if args.simulator_only:
        sources = (("TianxingChen/RoboTwin2.0", "dataset", SIMULATOR_ASSET_REVISION,
                    "simulator", ["background_texture.zip", "embodiments.zip", "objects.zip"]),)
    manifest_path = args.output / ("simulator_download_manifest.json" if args.simulator_only else "download_manifest.json")
    for repo, kind, revision, directory, patterns in sources:
        print(f"Downloading {repo}@{revision} to {args.output / directory}", flush=True)
        target = args.output / directory
        info = download_with_retries(repo, kind, revision, target, patterns, args.max_attempts)
        source = {"repo": repo, "revision": revision, "files": []}
        for entry in info.siblings:
            path = target / entry.rfilename
            if not path.is_file():
                continue
            if path.stat().st_size != entry.size:
                raise ValueError(f"Size mismatch: {path}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                    digest.update(block)
            sha = digest.hexdigest()
            if entry.lfs and sha != entry.lfs.sha256:
                raise ValueError(f"LFS SHA256 mismatch: {path}")
            source["files"].append({"path": str(path), "size": entry.size, "sha256": sha})
            print(f"Verified {path.name}: {entry.size} bytes", flush=True)
        manifest["sources"].append(source)
        write_manifest(manifest_path, manifest)
    manifest["status"] = "downloads_verified_not_extracted"
    write_manifest(manifest_path, manifest)
    print("Downloads verified; dataset extraction and GPU preflight still required.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except RequestException as exc:
        raise SystemExit(f"Network download stopped: {type(exc).__name__}; partial files retained") from None
