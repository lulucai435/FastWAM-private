"""Verify pinned supplemental dependencies and import the real simulator entrypoint.

Importing a task additionally initializes CuRobo CUDA extensions; request that
only on a GPU worker. Neither mode loads policy weights or creates a scene.
"""
import argparse
import base64
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import sys


def verify_record(root, expected_sha256, *, record_relative="h5py-3.14.0.dist-info/RECORD"):
    root = Path(root).resolve()
    record = (root / record_relative).resolve()
    if not record.is_relative_to(root):
        raise ValueError("Dependency RECORD path escapes installation root")
    data = record.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Supplemental dependency RECORD checksum mismatch")
    checked = 0
    for name, encoded_hash, size in csv.reader(data.decode().splitlines()):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Dependency RECORD path escapes installation root")
        if not encoded_hash:
            continue
        algorithm, expected = encoded_hash.split("=", 1)
        if algorithm != "sha256":
            raise ValueError("Expected SHA256 dependency hashes")
        content = path.read_bytes()
        actual = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
        if actual != expected or len(content) != int(size):
            raise ValueError(f"Dependency file changed: {name}")
        checked += 1
    if not checked:
        raise ValueError("Dependency RECORD contains no hashed files")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extras", type=Path, required=True)
    parser.add_argument("--record-sha256", required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", help="GPU-only: import the selected task and CUDA planner")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.extras = args.extras.resolve()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    checked = verify_record(args.extras, args.record_sha256)
    import h5py
    if h5py.__version__ != "3.14.0" or not Path(h5py.__file__).resolve().is_relative_to(args.extras.resolve()):
        raise ValueError("h5py was not imported from the verified supplemental directory")
    os.chdir(args.robotwin_root.resolve())
    sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "script")]
    runpy.run_path("script/eval_policy.py", run_name="robotwin_import_check")
    print("Verified h5py files and simulator entrypoint import", flush=True)
    if args.task:
        importlib.import_module(f"envs.{args.task}")
        print(f"Task import passed: {args.task}", flush=True)
    result = dict(passed=True, hashed_files_checked=checked, h5py_version=h5py.__version__,
                  extras=str(args.extras.resolve()), record_sha256=args.record_sha256,
                  entrypoint_import_passed=True, task_import_passed=bool(args.task), task=args.task,
                  gpu_render_verified=False, policy_quality_verified=False)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
