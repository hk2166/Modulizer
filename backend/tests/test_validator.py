"""
Unit tests for backend.audio.validator.

These are pure-function tests on synthesized audio — no model, no network,
fast. They lock in the validator's pass/fail behaviour and its friendly,
jargon-free error copy.
"""

from __future__ import annotations

from backend.audio.validator import (
    validate_clip,
    _amplitude_to_dbfs,
    _check_duration,
    _check_sample_rate,
    MIN_DURATION_S,
    MAX_DURATION_S,
    MIN_SAMPLE_RATE,
)


def test_good_clip_passes(good_clip):
    result = validate_clip(good_clip)
    assert result.valid, f"expected valid, got errors: {result.errors}"
    assert result.errors == []
    assert result.metadata["sample_rate"] == 24000
    assert MIN_DURATION_S <= result.metadata["duration_s"] <= MAX_DURATION_S


def test_too_short_clip_fails_with_friendly_message(too_short_clip):
    result = validate_clip(too_short_clip)
    assert not result.valid
    # Error should mention it was short, without ML jargon
    joined = " ".join(result.errors).lower()
    assert "short" in joined
    assert "snr" not in joined and "dbfs" not in joined


def test_clipping_clip_fails(clipping_clip):
    result = validate_clip(clipping_clip)
    assert not result.valid
    joined = " ".join(result.errors).lower()
    # Friendly copy talks about "too loud" / "distorted", not "clipping dBFS"
    assert "loud" in joined or "distorted" in joined


def test_mostly_silence_fails(mostly_silence_clip):
    result = validate_clip(mostly_silence_clip)
    assert not result.valid
    joined = " ".join(result.errors).lower()
    assert "silence" in joined or "speech" in joined


def test_unreadable_file_returns_friendly_error(tmp_path):
    bogus = tmp_path / "not-audio.wav"
    bogus.write_text("this is not a wav file")
    result = validate_clip(bogus)
    assert not result.valid
    assert result.errors
    assert "couldn't be read" in result.errors[0].lower()


# ── Individual check functions ────────────────────────────────────

def test_check_duration_bounds():
    assert _check_duration(MIN_DURATION_S - 0.5) is not None   # too short
    assert _check_duration(MAX_DURATION_S + 0.5) is not None   # too long
    assert _check_duration((MIN_DURATION_S + MAX_DURATION_S) / 2) is None  # ok


def test_check_sample_rate():
    assert _check_sample_rate(MIN_SAMPLE_RATE - 1) is not None
    assert _check_sample_rate(MIN_SAMPLE_RATE) is None
    assert _check_sample_rate(48000) is None


def test_amplitude_to_dbfs():
    assert _amplitude_to_dbfs(1.0) == 0.0
    assert _amplitude_to_dbfs(0.0) == -100.0        # silence floor
    assert round(_amplitude_to_dbfs(0.5), 1) == -6.0
