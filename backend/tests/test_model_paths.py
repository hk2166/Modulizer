"""
Where XTTS lives on disk, and whether /models/status finds it.

The test environment stubs out Coqui, so these exercise the fallback that
mirrors TTS 0.22's own folder rules.
"""

from __future__ import annotations

import sys
from pathlib import Path

from backend.core import settings

XTTS_SLUG = "tts_models--multilingual--multi-dataset--xtts_v2"


def _clear_overrides(monkeypatch):
    monkeypatch.delenv("TTS_HOME", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)


def test_tts_home_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("TTS_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", "/somewhere/else")
    assert settings.get_xtts_model_dir() == tmp_path / "tts" / XTTS_SLUG


def test_macos_default(monkeypatch):
    _clear_overrides(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    expected = Path.home() / "Library" / "Application Support" / "tts" / XTTS_SLUG
    assert settings.get_xtts_model_dir() == expected


def test_linux_default(monkeypatch):
    _clear_overrides(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    expected = Path.home() / ".local" / "share" / "tts" / XTTS_SLUG
    assert settings.get_xtts_model_dir() == expected


def test_windows_default(monkeypatch, tmp_path):
    _clear_overrides(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert settings.get_xtts_model_dir() == tmp_path / "tts" / XTTS_SLUG


def test_models_status_finds_downloaded_xtts(client, monkeypatch, tmp_path):
    monkeypatch.setenv("TTS_HOME", str(tmp_path))
    assert client.get("/models/status").json()["xtts_ready"] is False

    model_dir = tmp_path / "tts" / XTTS_SLUG
    model_dir.mkdir(parents=True)
    (model_dir / "model.pth").write_bytes(b"weights")

    data = client.get("/models/status").json()
    assert data["xtts_ready"] is True
    assert data["ready"] is True
