"""
Inference service concurrency and caching, with XTTS replaced by fakes.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import types

import numpy as np
import pytest

import backend.api.inference as inference_api
import backend.services.inference_service as svc


# ── Base model: loaded once, even under concurrent first requests ─────

def test_load_model_loads_once_under_concurrency(monkeypatch):
    loads = []

    class SlowTTS:
        def __init__(self, model_name):
            loads.append(model_name)
            time.sleep(0.05)  # widen the race window

        def to(self, device):
            return self

    monkeypatch.setattr(svc, "TTS", SlowTTS)
    monkeypatch.setattr(svc, "tts_model", None)

    threads = [threading.Thread(target=svc.load_model) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(loads) == 1


def test_synthesis_runs_one_at_a_time(monkeypatch, tmp_path):
    active = 0
    peak = 0
    guard = threading.Lock()

    def fake_synth_chunks(model, chunks, output_file, **kwargs):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with guard:
            active -= 1

    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"")
    monkeypatch.setattr(svc, "load_model", lambda: object())
    monkeypatch.setattr(svc, "_split_text", lambda text, lang: [text])
    monkeypatch.setattr(svc, "_synth_chunks", fake_synth_chunks)

    threads = [
        threading.Thread(
            target=svc.generate_speech,
            kwargs=dict(text="hi", output_path=str(tmp_path / f"o{i}.wav"), speaker_wav=str(ref)),
        )
        for i in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert peak == 1


# ── Voice Profile model: cached per checkpoint ─────────────────────────

@pytest.fixture
def fake_xtts(monkeypatch):
    """Install fake Coqui XTTS classes and count checkpoint loads."""
    loads = []

    class FakeConfig:
        def __init__(self):
            self.audio = types.SimpleNamespace(output_sample_rate=24000)

        def load_json(self, path):
            self.path = path

    class FakeModel:
        def load_checkpoint(self, config, checkpoint_path, eval):
            loads.append(checkpoint_path)

        def to(self, device):
            return self

        def get_conditioning_latents(self, **kwargs):
            return "latent", "embedding"

        def inference(self, **kwargs):
            return {"wav": np.full(2400, 0.1, dtype=np.float32)}

    class FakeXtts:
        @staticmethod
        def init_from_config(config):
            return FakeModel()

    config_mod = types.ModuleType("TTS.tts.configs.xtts_config")
    config_mod.XttsConfig = FakeConfig
    model_mod = types.ModuleType("TTS.tts.models.xtts")
    model_mod.Xtts = FakeXtts
    monkeypatch.setitem(sys.modules, "TTS.tts.configs.xtts_config", config_mod)
    monkeypatch.setitem(sys.modules, "TTS.tts.models.xtts", model_mod)

    monkeypatch.setattr(svc, "_split_text", lambda text, lang: [text])
    monkeypatch.setattr(svc, "_profile_model", None)
    monkeypatch.setattr(svc, "_profile_config", None)
    monkeypatch.setattr(svc, "_profile_key", None)
    return loads


def _profile_files(tmp_path):
    ckpt = tmp_path / "best_model.pth"
    ckpt.write_bytes(b"weights")
    config = tmp_path / "config.json"
    config.write_text("{}")
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"")
    return ckpt, config, ref


def _synth(tmp_path, ckpt, config, ref, name):
    return svc.generate_speech_from_checkpoint(
        text="hello",
        output_path=str(tmp_path / name),
        checkpoint_path=str(ckpt),
        config_path=str(config),
        speaker_wav=str(ref),
    )


def test_profile_model_is_cached_between_requests(fake_xtts, tmp_path):
    ckpt, config, ref = _profile_files(tmp_path)

    _synth(tmp_path, ckpt, config, ref, "a.wav")
    _synth(tmp_path, ckpt, config, ref, "b.wav")

    assert len(fake_xtts) == 1
    assert (tmp_path / "b.wav").exists()


def test_profile_model_reloads_after_retrain(fake_xtts, tmp_path):
    ckpt, config, ref = _profile_files(tmp_path)

    _synth(tmp_path, ckpt, config, ref, "a.wav")
    stat = ckpt.stat()
    os.utime(ckpt, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    _synth(tmp_path, ckpt, config, ref, "b.wav")

    assert len(fake_xtts) == 2


# ── /tts output naming ─────────────────────────────────────────────────

def test_tts_requests_get_distinct_output_files(client, monkeypatch):
    monkeypatch.setattr(
        inference_api, "generate_speech",
        lambda text, output_path, speaker_wav=None, language="en": output_path,
    )

    first = client.post("/tts", json={"text": "one"}).json()["output"]
    second = client.post("/tts", json={"text": "two"}).json()["output"]

    assert first != second
