import base64
import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_robotwin_eval_extras import verify_record


def fixture_record(tmp_path, name="module.py"):
    content = b"value = 1\n"
    (tmp_path / "module.py").write_bytes(content)
    record = tmp_path / "h5py-3.14.0.dist-info/RECORD"
    record.parent.mkdir()
    digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
    record.write_text(f"{name},sha256={digest},{len(content)}\n")
    return hashlib.sha256(record.read_bytes()).hexdigest()


def test_verified_record(tmp_path):
    digest = fixture_record(tmp_path)
    assert verify_record(tmp_path, digest) == 1


def test_corrupt_file_rejected(tmp_path):
    digest = fixture_record(tmp_path)
    (tmp_path / "module.py").write_text("changed")
    with pytest.raises(ValueError, match="file changed"):
        verify_record(tmp_path, digest)


def test_wrong_record_digest_rejected(tmp_path):
    fixture_record(tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        verify_record(tmp_path, "0" * 64)


def test_path_escape_rejected(tmp_path):
    digest = fixture_record(tmp_path, "../outside.py")
    with pytest.raises(ValueError, match="escapes"):
        verify_record(tmp_path, digest)


def test_worker_checks_task_before_loading_policy():
    text = (ROOT / "scripts/robotwin_h64_eval_preflight_worker.sh").read_text()
    assert text.index("verify_robotwin_eval_extras.py") < text.index("import torch")
    assert '--task click_alarmclock' in text
    assert 'PYTHONPATH="${H64_EVAL_EXTRA_DEPS}:' in text
