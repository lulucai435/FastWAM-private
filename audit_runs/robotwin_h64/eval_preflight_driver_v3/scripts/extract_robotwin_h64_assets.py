"""Extract verified official archives into new directories, retaining originals."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import subprocess
import tarfile
import tempfile
import zipfile


def verify_files(manifest):
    if manifest["status"] != "downloads_verified_not_extracted":
        raise ValueError("Downloads have not all passed verification")
    for source in manifest["sources"]:
        for record in source["files"]:
            path = Path(record["path"])
            if path.stat().st_size != record["size"]:
                raise ValueError(f"Downloaded size changed: {path}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError(f"Downloaded checksum changed: {path}")


def extract(root: Path, simulator: bool):
    name = "simulator" if simulator else "dataset"
    destination = root / f"extracted_{name}"
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing extraction: {destination}")
    manifest_path = root / ("simulator_download_manifest.json" if simulator else "download_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    verify_files(manifest)
    # Incomplete extractions remain in their unique staging directory for diagnosis.
    staging = Path(tempfile.mkdtemp(prefix=f".extract-{name}-", dir=root))
    print(f"Extracting into {staging}", flush=True)
    if simulator:
        for filename in ("background_texture.zip", "embodiments.zip", "objects.zip"):
            with zipfile.ZipFile(root / "simulator" / filename) as archive:
                for member in archive.infolist():
                    path = PurePosixPath(member.filename)
                    if (path.is_absolute() or ".." in path.parts
                            or stat.S_ISLNK(member.external_attr >> 16)):
                        raise ValueError(f"Unsafe archive entry: {member.filename}")
                archive.extractall(staging)
            print(f"Extracted {filename}", flush=True)
        for directory in ("background_texture", "embodiments", "objects"):
            if not (staging / directory).is_dir():
                raise FileNotFoundError(f"Missing extracted {directory}")
        relative_data = None
    else:
        if not hasattr(tarfile, "data_filter"):
            raise RuntimeError("Python with tarfile.data_filter is required for extraction")
        parts = [root / "dataset" / f"robotwin2.0.tar.gz.part-{i:02d}" for i in range(8)]
        for path in parts:
            if not path.is_file():
                raise FileNotFoundError(path)
        with subprocess.Popen(["cat", *map(str, parts)], stdout=subprocess.PIPE) as producer:
            with tarfile.open(fileobj=producer.stdout, mode="r|gz") as archive:
                for member in archive:
                    archive.extract(member, staging, filter="data")
            producer.stdout.close()
            if producer.wait() != 0:
                raise RuntimeError("Reading split dataset archive failed")
        candidates = [staging / "robotwin2.0", staging]
        datasets = [p for p in candidates if (p / "meta/info.json").is_file()]
        if len(datasets) != 1:
            raise ValueError("Expected one extracted LeRobot dataset")
        relative_data = str(datasets[0].relative_to(staging))
        info = json.loads((datasets[0] / "meta/info.json").read_text())
        if info["total_episodes"] <= 0 or info["total_frames"] <= 0:
            raise ValueError("Empty dataset")
    # Check again before rename so a completed extraction is never overwritten.
    if destination.exists():
        raise FileExistsError(destination)
    staging.rename(destination)
    result = {"status": "extracted", "download_manifest": str(manifest_path),
              "directory": str(destination),
              "dataset": str(destination / relative_data) if relative_data is not None else None}
    with (root / f"{name}_extraction.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--simulator", action="store_true")
    args = parser.parse_args()
    extract(args.root.resolve(), args.simulator)


if __name__ == "__main__":
    main()
