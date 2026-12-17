"""
Shared pytest fixtures for VoiceForge backend tests.

Test isolation
──────────────
`backend.core.settings` resolves DATA_DIR at import time from the OS data
directory. To keep tests from touching real user data we point XDG_DATA_HOME
at a temp directory *before* any backend module is imported. This must happen
at collection time, so it lives at module top-level here (conftest is imported
before the test modules).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# ── Redirect all app data to a throwaway dir BEFORE importing backend ──
_TMP_DATA = Path(tempfile.mkdtemp(prefix="voiceforge-test-"))
os.environ["XDG_DATA_HOME"] = str(_TMP_DATA)
# XDG_DATA_HOME is only honoured on Linux; this override works on every OS.
os.environ["VOICEFORGE_DATA_DIR"] = str(_TMP_DATA / "voiceforge")
os.environ.pop("VOICEFORGE_DEV", None)  # don't use the repo's data/ folder

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="session")
def client() -> TestClient:
    """A FastAPI TestClient wired to the real app (startup event runs)."""
    from backend.main import app

    with TestClient(app) as c:
        yield c


# ── Audio fixtures for validator / preprocessor tests ─────────────────

def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    sf.write(str(path), samples.astype("float32"), sample_rate)
    return path


@pytest.fixture
def tmp_audio_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def good_clip(tmp_path: Path) -> Path:
    """A ~6s, 24 kHz clip of speech-like tone with a quiet noise floor.

    Designed to pass all validator checks: right duration, right sample rate,
    not clipping, high SNR, mostly non-silent.
    """
    sr = 24000
    dur = 6.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # A couple of harmonics at a moderate level (peak ~0.5 → ~-6 dBFS, no clip)
    voice = 0.4 * np.sin(2 * np.pi * 160 * t) + 0.1 * np.sin(2 * np.pi * 320 * t)
    noise = 0.0005 * np.random.randn(t.size)  # very low noise floor
    samples = voice + noise
    return _write_wav(tmp_path / "good.wav", samples, sr)


@pytest.fixture
def too_short_clip(tmp_path: Path) -> Path:
    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False)  # 1 second — too short
    samples = 0.4 * np.sin(2 * np.pi * 160 * t)
    return _write_wav(tmp_path / "short.wav", samples, sr)


@pytest.fixture
def clipping_clip(tmp_path: Path) -> Path:
    sr = 24000
    dur = 5.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # Amplitude 1.5 then hard-clipped to [-1, 1] → peak at 0 dBFS (clipping)
    samples = np.clip(1.5 * np.sin(2 * np.pi * 160 * t), -1.0, 1.0)
    return _write_wav(tmp_path / "clip.wav", samples, sr)


@pytest.fixture
def mostly_silence_clip(tmp_path: Path) -> Path:
    sr = 24000
    dur = 6.0
    n = int(sr * dur)
    samples = np.zeros(n, dtype="float32")
    # Only the first 0.5s has speech; the rest is silence (>70% silent)
    speech_n = int(sr * 0.5)
    t = np.linspace(0, 0.5, speech_n, endpoint=False)
    samples[:speech_n] = 0.4 * np.sin(2 * np.pi * 160 * t)
    return _write_wav(tmp_path / "silence.wav", samples, sr)
