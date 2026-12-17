"""Offline tests for pretrained metadata retry handling."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
from requests import Response
from requests.exceptions import ConnectionError, HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_robotwin_pretrained_assets as verify


def test_metadata_retries_transient_failure_without_leaking_url(monkeypatch, capsys):
    calls = []
    expected = object()

    def model_info(repo, **kwargs):
        calls.append((repo, kwargs))
        if len(calls) == 1:
            raise ConnectionError("secret-signed-url")
        return expected

    monkeypatch.setattr(verify.time, "sleep", lambda _: None)
    assert verify.official_metadata(SimpleNamespace(model_info=model_info), "repo") is expected
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "secret-signed-url" not in capsys.readouterr().out


@pytest.mark.parametrize("status,expected_calls", [(403, 1), (503, 4)])
def test_metadata_retry_is_bounded(monkeypatch, status, expected_calls):
    calls = []
    response = Response()
    response.status_code = status

    def model_info(*args, **kwargs):
        calls.append(1)
        raise HTTPError("private-url", response=response)

    monkeypatch.setattr(verify.time, "sleep", lambda _: None)
    with pytest.raises(HTTPError):
        verify.official_metadata(SimpleNamespace(model_info=model_info), "repo")
    assert len(calls) == expected_calls


def test_converted_weights_use_modelscope_file_revisions(monkeypatch):
    repo = verify.MODELSCOPE_REPO
    entries = [{"Path": name, "Size": 42, "Sha256": "expected-sha", "Revision": "file-commit"}
               for name in verify.SOURCES[repo]]
    response = SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"Data": {"Files": entries}})
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(verify.requests, "get", get)
    info = verify.official_metadata(None, repo)
    assert len(info.siblings) == 2
    assert info.siblings[0].file_revision == "file-commit"
    assert info.siblings[0].lfs.sha256 == "expected-sha"
    assert calls[0][0].startswith("https://www.modelscope.cn/api/v1/models/")
    entries.pop()
    with pytest.raises(ValueError, match="omitted"):
        verify.official_metadata(None, repo)
