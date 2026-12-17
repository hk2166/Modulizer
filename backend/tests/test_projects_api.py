"""
Project lifecycle tests: delete and profile import/export.

Data goes to a temp dir (see conftest.py).
"""

from __future__ import annotations

import io
import zipfile

from backend.core.settings import DATA_DIR


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _upload_zip(client, payload: bytes):
    return client.post(
        "/projects/import-profile",
        files={"file": ("profile.zip", payload, "application/zip")},
    )


def test_tests_use_temp_data_dir():
    """Guard: tests must never write into the real user data folder."""
    assert "voiceforge-test-" in str(DATA_DIR)


def test_delete_project_removes_it(client):
    project = client.post("/projects", json={"name": "Doomed"}).json()

    r = client.delete(f"/projects/{project['id']}")
    assert r.status_code == 204
    assert not (DATA_DIR / "projects" / project["id"]).exists()
    assert client.get(f"/projects/{project['id']}").status_code == 404


def test_delete_missing_project_404(client):
    assert client.delete("/projects/no-such-project").status_code == 404


def test_import_profile_restores_checkpoints(client):
    payload = _make_zip({
        "metadata/project.json": b'{"name": "Shared voice"}',
        "checkpoints/run-1/best_model.pth": b"weights",
        "checkpoints/run-1/config.json": b"{}",
    })

    r = _upload_zip(client, payload)
    assert r.status_code == 201
    project = r.json()
    assert project["name"] == "Shared voice (imported)"
    ckpt = DATA_DIR / "projects" / project["id"] / "checkpoints" / "run-1" / "best_model.pth"
    assert ckpt.read_bytes() == b"weights"


def test_import_profile_rejects_path_traversal(client):
    """A zip entry must not be able to write outside its project folder."""
    escape_target = DATA_DIR / "zip-slip-pwned.txt"
    payload = _make_zip({
        "checkpoints/../../../zip-slip-pwned.txt": b"owned",
    })

    (DATA_DIR / "projects").mkdir(parents=True, exist_ok=True)
    before = {p.name for p in (DATA_DIR / "projects").iterdir()}
    r = _upload_zip(client, payload)

    assert r.status_code == 422
    assert not escape_target.exists()
    # The half-imported project must not be left behind.
    after = {p.name for p in (DATA_DIR / "projects").iterdir()}
    assert after == before

