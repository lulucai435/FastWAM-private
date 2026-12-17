"""Download the original pinned V2 inputs. Only stdlib, curl and cat required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from extract_robotwin_h64_assets import extract

FILES = json.loads((HERE / "assets.json").read_text())
GROUPS = ("release", "models", "simulator", "dataset", "dit")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def valid(path, record):
    return path.is_file() and path.stat().st_size == record["size"] and digest(path) == record["sha256"]


def fetch(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not valid(path, record):
            raise ValueError(f"Existing file failed verification. Move it aside before retrying: {path}")
        return
    part = path.with_name(path.name + ".partial")
    for attempt in range(6):
        if part.exists() and part.stat().st_size >= record["size"]:
            if valid(part, record):
                break
            raise ValueError(f"Bad partial file, inspect and move aside: {part}")
        result = subprocess.run(["curl", "--fail", "--location", "--proto", "=https",
                                 "--silent", "--show-error", "--connect-timeout", "30",
                                 "--speed-time", "120", "--speed-limit", "1000",
                                 "--continue-at", "-", "--output", str(part), record["url"]])
        if result.returncode == 0 and valid(part, record):
            break
        if result.returncode == 33 and part.exists():
            # A server without range support requires a fresh download.
            part.rename(part.with_name(part.name + f".interrupted-{time.time_ns()}"))
        time.sleep(min(2 ** attempt, 20))
    else:
        raise RuntimeError(f"Download incomplete: {part}. Rerun the same command to resume.")
    os.replace(part, path)


def check_extracted(root, group):
    dest = root / ("extracted_" + group)
    if group == "simulator":
        for name in ("objects", "embodiments", "background_texture"):
            if not (dest / name).is_dir() or not any((dest / name).iterdir()):
                raise FileNotFoundError(dest / name)
    else:
        info = json.loads((dest / "robotwin2.0/meta/info.json").read_text())
        if info["total_frames"] <= 0 or info["total_episodes"] <= 0:
            raise ValueError("Empty demonstration dataset")


def prepare(root, groups, plan=False, verify=False):
    selected = {k: v for k, v in FILES.items() if v["group"] in groups}
    print(f"{len(selected)} inputs, {sum(r['size'] for r in selected.values()) / 1e9:.2f} GB before extraction", flush=True)
    for group in GROUPS:
        if group not in groups:
            continue
        records = []
        for rel, r in selected.items():
            if r["group"] != group:
                continue
            p = root / rel
            print(f"{rel}  {r['size']:,} bytes", flush=True)
            if plan:
                continue
            if verify:
                if not valid(p, r):
                    raise ValueError(f"Missing or corrupt: {p}")
            else:
                fetch(p, r)
            records.append(dict(path=str(p), size=r["size"], sha256=r["sha256"]))
        if plan or group not in ("simulator", "dataset"):
            continue
        if not verify and not (root / ("extracted_" + group)).exists():
            manifest = root / ("simulator_download_manifest.json" if group == "simulator" else "download_manifest.json")
            data = dict(status="downloads_verified_not_extracted", sources=[dict(files=records)])
            if manifest.exists() and json.loads(manifest.read_text()) != data:
                raise FileExistsError(f"Different download manifest: {manifest}. Use a fresh FW_HOME.")
            manifest.write_text(json.dumps(data, indent=2))
            extract(root, group == "simulator")
        check_extracted(root, group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    parser.add_argument("--root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    prepare(args.root.expanduser().resolve(), args.groups, args.plan, args.verify)
