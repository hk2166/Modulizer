"""
Sidecar wiring: how the frontend child is launched and how it finds the backend.
"""

from __future__ import annotations

import json
import sys
import types

import backend.sidecar as sidecar


def test_frontend_command_from_source(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert sidecar.frontend_command() == [sys.executable, "-m", "frontend.app"]


def test_frontend_command_when_frozen(monkeypatch):
    """A PyInstaller build must re-run itself in frontend mode, not use -m."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert sidecar.frontend_command() == [sys.executable, sidecar.FRONTEND_FLAG]


def test_main_dispatches_to_frontend(monkeypatch):
    calls = []
    fake_app = types.ModuleType("frontend.app")
    fake_app.main = lambda: calls.append("frontend")
    monkeypatch.setitem(sys.modules, "frontend.app", fake_app)
    monkeypatch.setattr(sidecar.asyncio, "run", lambda coro: calls.append("serve") or coro.close())
    monkeypatch.setattr(sys, "argv", ["voiceforge-sidecar", sidecar.FRONTEND_FLAG])

    sidecar.main()

    assert calls == ["frontend"]


def test_client_prefers_env_url(monkeypatch):
    from frontend import client

    monkeypatch.setenv("VOICEFORGE_BACKEND_URL", "http://127.0.0.1:54321/")
    assert client.resolve_base_url() == "http://127.0.0.1:54321"


def test_client_falls_back_to_port_file(monkeypatch, tmp_path):
    from frontend import client

    port_file = tmp_path / "backend-port.json"
    port_file.write_text(json.dumps({"base_url": "http://127.0.0.1:40404"}))
    monkeypatch.delenv("VOICEFORGE_BACKEND_URL", raising=False)
    monkeypatch.setenv("VOICEFORGE_PORT_FILE", str(port_file))

    assert client.resolve_base_url() == "http://127.0.0.1:40404"


def test_client_default_url(monkeypatch, tmp_path):
    from frontend import client

    monkeypatch.delenv("VOICEFORGE_BACKEND_URL", raising=False)
    monkeypatch.setenv("VOICEFORGE_PORT_FILE", str(tmp_path / "missing.json"))

    assert client.resolve_base_url() == client.DEFAULT_BASE_URL
