"""Saved and uploaded WAV announcement library management."""

from __future__ import annotations

import io
import logging
import re
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

SAFE_WAV_STEM = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class SavedAnnouncement:
    """Metadata for a WAV file stored in the user's announcement library."""

    id: str
    name: str
    filename: str
    size_bytes: int
    duration_seconds: float

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize metadata for JSON API responses."""
        return asdict(self)


def sanitize_wav_id(name: str) -> str:
    """Normalize a user-provided title or filename into a safe WAV stem."""
    base = Path(name).name
    if base.lower().endswith(".wav"):
        base = base[:-4]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
    if not cleaned or not SAFE_WAV_STEM.match(cleaned):
        raise ValueError(f"Invalid WAV name: {name}")
    return cleaned[:96]


def validate_wav_bytes(wav_bytes: bytes) -> float:
    """Validate WAV header readability and return duration in seconds."""
    if not wav_bytes:
        raise ValueError("WAV file is empty")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"Invalid WAV audio file: {exc}") from exc

    if rate <= 0 or frames <= 0:
        raise ValueError("WAV file contains no audio frames")
    return round(frames / rate, 2)


def list_saved_wavs(saved_dir: Path) -> list[SavedAnnouncement]:
    """List all valid WAV files stored in saved_dir."""
    if not saved_dir.is_dir():
        return []

    items: list[SavedAnnouncement] = []
    for wav_path in sorted(saved_dir.glob("*.wav")):
        try:
            duration = validate_wav_bytes(wav_path.read_bytes())
        except (OSError, ValueError) as exc:
            LOGGER.warning("Skipping invalid WAV %s: %s", wav_path.name, exc)
            continue
        stem = wav_path.stem
        items.append(
            SavedAnnouncement(
                id=stem,
                name=stem.replace("_", " "),
                filename=wav_path.name,
                size_bytes=wav_path.stat().st_size,
                duration_seconds=duration,
            )
        )
    return items


def save_wav_to_library(
    saved_dir: Path,
    name: str,
    wav_bytes: bytes,
    max_bytes: int,
) -> SavedAnnouncement:
    """Validate and save a WAV file to the announcement library."""
    if len(wav_bytes) > max_bytes:
        raise ValueError(f"WAV file exceeds size limit ({max_bytes} bytes)")

    duration = validate_wav_bytes(wav_bytes)
    wav_id = sanitize_wav_id(name)

    saved_dir.mkdir(parents=True, exist_ok=True)
    dest = saved_dir / f"{wav_id}.wav"
    dest.write_bytes(wav_bytes)
    LOGGER.info("Saved WAV '%s' (%d bytes, %.2fs)", dest.name, len(wav_bytes), duration)
    return SavedAnnouncement(
        id=wav_id,
        name=wav_id.replace("_", " "),
        filename=dest.name,
        size_bytes=len(wav_bytes),
        duration_seconds=duration,
    )


def resolve_saved_wav(saved_dir: Path, wav_id: str) -> Path:
    """Resolve a saved WAV path by ID safely."""
    safe_id = sanitize_wav_id(wav_id)
    target = saved_dir / f"{safe_id}.wav"
    if not target.is_file():
        raise FileNotFoundError(f"Saved WAV not found: {wav_id}")
    return target


def delete_saved_wav(saved_dir: Path, wav_id: str) -> None:
    """Delete a saved WAV file from the library."""
    target = resolve_saved_wav(saved_dir, wav_id)
    target.unlink()
    LOGGER.info("Deleted saved WAV '%s'", target.name)
