"""
Gradio training flow: the Stop button and status-driven outcomes.
Skipped when Gradio isn't installed.
"""

from __future__ import annotations

import pytest

gr = pytest.importorskip("gradio")

from frontend import app, client  # noqa: E402


def _fast_training(monkeypatch, statuses):
    """Skip preprocess/dataset steps and replay `statuses` for the train job."""
    def instant_poll(job_id, max_seconds=600):
        yield "done", None, {"ok": True}

    replay = iter(statuses)
    monkeypatch.setattr(app, "_poll_job", instant_poll)
    monkeypatch.setattr(app.time, "sleep", lambda s: None)
    monkeypatch.setattr(client, "start_preprocess", lambda pid: {"job_id": "pre"})
    monkeypatch.setattr(client, "build_dataset", lambda pid, language="en": {"job_id": "ds"})
    monkeypatch.setattr(client, "start_training", lambda pid, language="en": {"job_id": "train-1"})
    monkeypatch.setattr(client, "get_job", lambda job_id: next(replay))


def test_training_publishes_job_id_and_reports_cancel(monkeypatch):
    _fast_training(monkeypatch, [
        {"status": "running", "message": "Learning your voice", "eta_seconds": 120},
        {"status": "cancelled", "message": "Stopping..."},
    ])

    outputs = list(app.on_start_training("proj", "English"))

    assert outputs[-1][3] == "train-1"           # job id reaches the gr.State
    assert "stopped" in outputs[-1][0].lower()    # cancel reported, not "timed out"


def test_training_reports_backend_failure(monkeypatch):
    _fast_training(monkeypatch, [
        {"status": "failed", "error": "Ran out of GPU memory."},
    ])

    outputs = list(app.on_start_training("proj", "English"))

    assert "Ran out of GPU memory." in outputs[-1][0]


def test_training_reports_completion(monkeypatch):
    _fast_training(monkeypatch, [
        {"status": "running", "message": "Almost there", "validation_sample_path": "/tmp/s1.wav"},
        {"status": "completed", "message": "Voice profile is ready.", "result": {}},
    ])

    outputs = list(app.on_start_training("proj", "English"))

    assert "ready" in outputs[-1][0].lower()
    assert "/tmp/s1.wav" in [o[2] for o in outputs]


def test_cancel_button_calls_backend(monkeypatch):
    cancelled = []
    monkeypatch.setattr(client, "cancel_job", lambda job_id: cancelled.append(job_id) or {})

    message = app.on_cancel_training("train-1")

    assert cancelled == ["train-1"]
    assert "Stopping" in message


def test_cancel_before_training_starts():
    assert "hasn't started" in app.on_cancel_training(None)


def test_stop_button_is_wired():
    """The Stop button must have a click handler pointing at on_cancel_training."""
    blocks = app.build_app()
    fns = [getattr(f, "fn", None) for f in blocks.fns.values()]
    assert app.on_cancel_training in fns
