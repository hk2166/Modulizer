"""Smoke test for the logger — it should be importable and emit without error."""

from backend.core.logger import logger


def test_logger_emits():
    # Should not raise; exercises the configured handlers/formatters.
    logger.info("VoiceForge logger initialized successfully.")
    assert logger.name


def test_logger_levels_callable():
    for level in (logger.debug, logger.info, logger.warning, logger.error):
        level("test message")
