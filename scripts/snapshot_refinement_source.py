"""Freeze the current inference-audit source and verify its SHA256 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def include_source(relative, include_robotwin=False):
    return (relative.split("/")[0] in ("src", "configs", "experiments", "scripts", "tests", "docs")
            or relative in ("pyproject.toml", "uv.lock", ".python-version",
                            "audit_runs/local_integration_error_20260916_v1/sample_manifest.json")
            or (include_robotwin and relative.startswith("third_party/RoboTwin/")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--include-robotwin", action="store_true",
                        help="Include vendored RoboTwin source/configs when creating an evaluation snapshot")
    args = parser.parse_args()
    if bool(args.create) == bool(args.verify):
        parser.error("Specify exactly one of --create/--verify")
    if args.create:
        root = Path(__file__).resolve().parents[1]
        target = args.create.resolve()
        target.mkdir(parents=True, exist_ok=False)
        git = ["git", f"--git-dir={root / '.git'}", f"--work-tree={root}"]
        revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        paths = subprocess.check_output(git + ["ls-files", "--cached", "--others", "--exclude-standard", "-z"])
        relative_paths = set(paths.decode().split("\0")) - {""}
        # Audit inputs live under the ignored audit_runs/ tree, so git's normal
        # tracked/untracked enumeration cannot discover them. Add required,
        # immutable inputs explicitly before applying the allowlist below.
        audit_inputs = (
            "audit_runs/local_integration_error_20260916_v1/sample_manifest.json",
            "tests/test_local_integration_error_core.py",
            "tests/test_local_integration_error_summary.py",
            "tests/test_adaptive_replay_core.py",
            "tests/test_adaptive_replay_summary.py",
            "tests/test_adaptive_closed_loop.py",
            "tests/test_fixed_n_closed_loop.py",
        )
        relative_paths.update(path for path in audit_inputs if (root / path).is_file())
        relative_paths.update(str(path.relative_to(root)) for path in (root / "tests").glob("test_future_prior*.py"))
        files = []
        for relative in sorted(relative_paths):
            source = root / relative
            if not source.is_file() or source.is_symlink():
                continue
            if not include_source(relative, args.include_robotwin):
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            files.append(dict(path=relative, sha256=digest(destination)))
        manifest = dict(base_commit=revision, source_root=str(root), files=files)
        manifest["content_sha256"] = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        (target / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        target = args.verify.resolve()
        manifest = json.loads((target / "SOURCE_MANIFEST.json").read_text())
        for record in manifest["files"]:
            if digest(target / record["path"]) != record["sha256"]:
                raise RuntimeError(f"Snapshot integrity failure: {record['path']}")
        assert hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest() == manifest["content_sha256"]
    print(json.dumps(dict(snapshot=str(target), base_commit=manifest["base_commit"], files=len(manifest["files"]), content_sha256=manifest["content_sha256"])))


if __name__ == "__main__":
    main()
