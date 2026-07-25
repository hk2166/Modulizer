"""
API smoke tests for VoiceForge.

Covers the routes the app depends on at startup and through the Quick Clone
lifecycle, without triggering the heavy XTTS model load. The one route that
would load the model (`POST /tts`) is tested with `generate_speech` patched
so we verify the HTTP contract, not the model itself.

All data is written to a temp dir (see conftest.py), so these never touch
real user projects.
"""

from __future__ import annotations

import backend.api.inference as inference_api


# ── Startup / health ──────────────────────────────────────────────

def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_system_profile_shape(client):
    r = client.get("/system")
    assert r.status_code == 200
    data = r.json()
    # Hardware profile must expose the sections the UI gates on.
    assert "gpu" in data
    assert "ram" in data
    assert "disk" in data


def test_models_status_is_pure_disk_check(client):
    """/models/status must respond instantly and never trigger a download."""
    r = client.get("/models/status")
    assert r.status_code == 200
    data = r.json()
    assert "ready" in data
    assert "xtts_ready" in data
    assert isinstance(data["downloads"], list)


def test_frontend_url_route(client):
    r = client.get("/frontend-url")
    assert r.status_code == 200
    assert "url" in r.json()


# ── Project lifecycle ─────────────────────────────────────────────

def test_create_and_get_project(client):
    r = client.post("/projects", json={"name": "Test Voice"})
    assert r.status_code == 201, r.text
    project = r.json()
    assert "id" in project
    assert project["name"] == "Test Voice"

    pid = project["id"]
    r2 = client.get(f"/projects/{pid}")
    assert r2.status_code == 200
    assert r2.json()["id"] == pid


def test_get_missing_project_404(client):
    r = client.get("/projects/does-not-exist")
    assert r.status_code == 404


def test_list_projects_includes_created(client):
    created = client.post("/projects", json={"name": "Listed Voice"}).json()
    r = client.get("/projects")
    assert r.status_code == 200
    ids = [p["id"] for p in r.json()]
    assert created["id"] in ids


def test_create_project_rejects_empty_name(client):
    r = client.post("/projects", json={"name": ""})
    assert r.status_code == 422  # pydantic min_length=1


# ── Jobs ──────────────────────────────────────────────────────────

def test_get_missing_job_404(client):
    r = client.get("/jobs/no-such-job")
    assert r.status_code == 404


def test_cancel_missing_job_404(client):
    r = client.post("/jobs/no-such-job/cancel")
    assert r.status_code == 404


# ── /tts contract (model patched out) ─────────────────────────────

def test_tts_contract(client, monkeypatch):
    """POST /tts returns the expected shape without loading XTTS."""
    def fake_generate_speech(text, output_path, speaker_wav=None, language="en"):
        return output_path

    monkeypatch.setattr(inference_api, "generate_speech", fake_generate_speech)

    r = client.post("/tts", json={"text": "hello there", "language": "en"})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["output"].endswith(".wav")
