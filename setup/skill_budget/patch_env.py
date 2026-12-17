"""Apply exactly the two upstream RoboTwin edits, only in the dedicated venv."""
import hashlib
import json
from pathlib import Path
import re
import sys
import sysconfig


def patch():
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Use the isolated V2 virtual environment")
    for rule in json.loads(Path(__file__).with_name("patches.json").read_text()):
        p = Path(sysconfig.get_path("purelib")) / rule["path"]
        old = p.read_bytes()
        h = hashlib.sha256(old).hexdigest()
        if h == rule["after_sha256"]:
            continue
        if h != rule["before_sha256"]:
            raise ValueError(f"Unknown version, will not patch {p}")
        if p.name == "urdf_loader.py":
            new = re.sub(rb'"r"\) as', b'"r", encoding="utf-8") as', old)
        else:
            new = old.replace(b'< 1e-4 or collide or not within_joint_limit:',
                              b'< 1e-4 or not within_joint_limit:')
        if hashlib.sha256(new).hexdigest() != rule["after_sha256"]:
            raise ValueError(f"Unexpected patch result for {p}")
        temp = p.with_suffix(".patched")
        temp.write_bytes(new)
        temp.replace(p)
        print("Patched", p)


if __name__ == "__main__":
    patch()
