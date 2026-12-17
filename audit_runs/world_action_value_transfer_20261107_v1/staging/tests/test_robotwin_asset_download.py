"""Network retry tests without network calls or large downloads."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
from requests.exceptions import ChunkedEncodingError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_robotwin_h64_assets as assets


def test_resume_uses_same_pinned_target_without_forcing_download(monkeypatch, tmp_path):
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ChunkedEncodingError("test connection interrupted")
    info = object()
    monkeypatch.setattr(assets, "snapshot_download", download)
    monkeypatch.setattr(assets, "HfApi", lambda: SimpleNamespace(repo_info=lambda *a, **k: info))
    monkeypatch.setattr(assets.time, "sleep", lambda _: None)
    assert assets.download_with_retries("repo", "dataset", "pinned", tmp_path, ["part-*"], 2) is info
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "force_download" not in calls[0]
    assert calls[0]["revision"] == "pinned"


def test_retries_are_bounded_and_integrity_errors_not_retried(monkeypatch, tmp_path):
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        raise ChunkedEncodingError("test")
    monkeypatch.setattr(assets, "snapshot_download", download)
    monkeypatch.setattr(assets.time, "sleep", lambda _: None)
    with pytest.raises(ChunkedEncodingError):
        assets.download_with_retries("repo", "dataset", "pinned", tmp_path, ["part-*"], 3)
    assert len(calls) == 3
    def bad_file(**kwargs):
        raise ValueError("checksum mismatch")
    monkeypatch.setattr(assets, "snapshot_download", bad_file)
    with pytest.raises(ValueError, match="checksum"):
        assets.download_with_retries("repo", "dataset", "pinned", tmp_path, ["part-*"], 3)
