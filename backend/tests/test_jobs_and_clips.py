"""
Job cancellation semantics, clip deletion, and checkpoint selection.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.core.settings import DATA_DIR
from backend.jobs.job_manager import JobManager
from backend.jobs.job_status import JobStatus
from backend.pipelines.training import _find_checkpoints


# ── Jobs ───────────────────────────────────────────────────────────────

def test_cancelled_job_stays_cancelled_when_worker_completes():
    jm = JobManager()
    job = jm.create_job("training")
    jm.start_job(job.id)

    assert jm.cancel_job(job.id) is True
    jm.complete_job(job.id, result={"last_checkpoint": "ckpt.pth"})

    assert job.status == JobStatus.CANCELLED
    assert job.result == {"last_checkpoint": "ckpt.pth"}  # saved work still reported


def test_cancelled_job_stays_cancelled_when_worker_errors():
    jm = JobManager()
    job = jm.create_job("import")
    jm.start_job(job.id)
    jm.cancel_job(job.id)

    jm.fail_job(job.id, error="interrupted")

    assert job.status == JobStatus.CANCELLED


def test_cancel_before_start_is_not_undone_by_start():
    jm = JobManager()
    job = jm.create_job("preprocess")
    jm.cancel_job(job.id)

    jm.start_job(job.id)

    assert job.status == JobStatus.CANCELLED


def test_finished_job_cannot_be_cancelled():
    jm = JobManager()
    job = jm.create_job("preprocess")
    jm.start_job(job.id)
    jm.complete_job(job.id)

    assert jm.cancel_job(job.id) is False
    assert job.status == JobStatus.COMPLETED


# ── Clips ──────────────────────────────────────────────────────────────

def _wav_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "clip.wav"
    sf.write(str(path), np.zeros(24000, dtype="float32"), 24000)
    return path.read_bytes()


def test_delete_clip_removes_processed_and_cleaned_copies(client, tmp_path):
    project = client.post("/projects", json={"name": "Clips"}).json()
    project_dir = DATA_DIR / "projects" / project["id"]

    upload = client.post(
        f"/projects/{project['id']}/clips",
        files={"file": ("clip.wav", _wav_bytes(tmp_path), "audio/wav")},
    ).json()
    clip_id = upload["clip_id"]

    # Stand-ins for what preprocessing and reference cleaning produce.
    for derived in ("processed", "cleaned"):
        (project_dir / derived).mkdir(parents=True, exist_ok=True)
        (project_dir / derived / f"{clip_id}.wav").write_bytes(b"derived")

    r = client.delete(f"/projects/{project['id']}/clips/{clip_id}")

    assert r.status_code == 204
    for folder in ("raw", "processed", "cleaned"):
        assert not (project_dir / folder / f"{clip_id}.wav").exists()


# ── Checkpoints ────────────────────────────────────────────────────────

def _touch(path: Path, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"weights")
    os.utime(path, (mtime, mtime))
    return path


def test_find_checkpoints_prefers_newest_best_model(tmp_path):
    _touch(tmp_path / "run-a" / "best_model.pth", 1_000)
    newest = _touch(tmp_path / "run-b" / "best_model.pth", 3_000)
    _touch(tmp_path / "run-c" / "best_model.pth", 2_000)
    latest = _touch(tmp_path / "run-b" / "checkpoint_200.pth", 3_100)
    _touch(tmp_path / "run-a" / "checkpoint_100.pth", 1_100)

    best, last = _find_checkpoints(tmp_path)

    assert best == newest
    assert last == latest


def test_find_checkpoints_missing_dir(tmp_path):
    assert _find_checkpoints(tmp_path / "nope") == (None, None)
