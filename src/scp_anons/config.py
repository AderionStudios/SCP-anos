"""Configuration dataclasses and logging setup for SCP Anons."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MAX_UPLOAD_BYTES = 150 * 1024 * 1024  # 150 MB


@dataclass(frozen=True)
class AppPaths:
    """Filesystem locations used by the web server and TTS studio."""

    project_root: Path
    models_dir: Path
    audio_dir: Path
    chime_path: Path
    kokoro_dir: Path | None = None
    templates_path: Path | None = None
    saved_dir: Path | None = None

    def resolved_kokoro_dir(self) -> Path:
        """Return the Kokoro voice directory, defaulting to models/kokoro."""
        return self.kokoro_dir or (self.models_dir / "kokoro")

    def resolved_templates_path(self) -> Path:
        """Return the templates JSON path, defaulting to data/templates.json."""
        return self.templates_path or (self.project_root / "data" / "templates.json")

    def resolved_saved_dir(self) -> Path:
        """Return the saved WAV library directory, defaulting to assets/saved."""
        return self.saved_dir or (self.project_root / "assets" / "saved")

    def resolved_xtts_dir(self) -> Path:
        """Return the XTTS-v2 reference WAV directory, defaulting to models/xtts."""
        return self.models_dir / "xtts"

    def resolved_lexicon_path(self) -> Path:
        """Return the pronunciation lexicon JSON path."""
        return self.project_root / "data" / "lexicon.json"

    def resolved_rvc_dir(self) -> Path:
        """Return the local RVC .pth model directory, defaulting to models/rvc."""
        return self.models_dir / "rvc"

    def resolved_alarm_path(self, alarm_type: str) -> Path | None:
        """Resolve the WAV path for a given alarm type."""
        mapping: dict[str, Path] = {
            "chime": self.chime_path,
            "us_eas": self.audio_dir / "alarm_us_eas.wav",
            "emergency": self.audio_dir / "alarm_us_eas.wav",
        }
        return mapping.get(alarm_type)


@dataclass(frozen=True)
class ServerConfig:
    """Runtime settings for the local HTTP server."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    debug: bool = False
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES


def get_default_paths(project_root: Path | None = None) -> AppPaths:
    """Resolve standard project directories from the repository root."""
    root = project_root or Path(__file__).resolve().parent.parent.parent
    audio_dir = root / "assets" / "audio"
    models_dir = root / "models"
    return AppPaths(
        project_root=root,
        models_dir=models_dir,
        audio_dir=audio_dir,
        chime_path=audio_dir / "intro_chime.wav",
        kokoro_dir=models_dir / "kokoro",
        templates_path=root / "data" / "templates.json",
        saved_dir=root / "assets" / "saved",
    )


def configure_logging(debug: bool) -> None:
    """Configure root logging with INFO or DEBUG verbosity."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
