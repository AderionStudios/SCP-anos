"""Unit tests for scp_anons.config."""

from __future__ import annotations

import logging
from pathlib import Path

from scp_anons.config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    ServerConfig,
    configure_logging,
    get_default_paths,
)


def test_get_default_paths_with_custom_root(tmp_path: Path) -> None:
    """Paths should resolve cleanly relative to an explicit root."""
    paths = get_default_paths(tmp_path)
    assert paths.project_root == tmp_path
    assert paths.models_dir == tmp_path / "models"
    assert paths.audio_dir == tmp_path / "assets" / "audio"
    assert paths.chime_path == tmp_path / "assets" / "audio" / "intro_chime.wav"


def test_server_config_defaults() -> None:
    """ServerConfig should expose safe local defaults."""
    cfg = ServerConfig()
    assert cfg.host == DEFAULT_HOST
    assert cfg.port == DEFAULT_PORT
    assert cfg.debug is False
    assert cfg.max_upload_bytes > 0


def test_configure_logging_switches_level() -> None:
    """configure_logging must set DEBUG when debug=True and INFO otherwise."""
    configure_logging(debug=True)
    assert logging.getLogger().level == logging.DEBUG
    configure_logging(debug=False)
    assert logging.getLogger().level == logging.INFO
