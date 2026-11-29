"""Offline Coqui XTTS-v2 voice cloning wrapper using reference WAV samples."""

from __future__ import annotations

import importlib.util
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scp_anons.library import sanitize_wav_id, validate_wav_bytes

LOGGER = logging.getLogger(__name__)

XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"


class XttsError(RuntimeError):
    """Raised when XTTS-v2 is unavailable or synthesis fails."""


@dataclass(frozen=True)
class XttsSpeaker:
    """Metadata for a reference WAV voice sample used by XTTS-v2."""

    id: str
    name: str
    wav_path: Path
    size_bytes: int
    duration_seconds: float

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize speaker metadata without internal filesystem paths."""
        data = asdict(self)
        data.pop("wav_path")
        return data


def is_xtts_available() -> bool:
    """Return True when coqui-tts (TTS) and torchaudio are installed."""
    return (
        importlib.util.find_spec("TTS") is not None
        and importlib.util.find_spec("torchaudio") is not None
    )


def list_xtts_speakers(xtts_dir: Path) -> list[XttsSpeaker]:
    """List valid reference WAV speakers stored in xtts_dir."""
    if not xtts_dir.is_dir():
        return []

    speakers: list[XttsSpeaker] = []
    for wav_path in sorted(xtts_dir.glob("*.wav")):
        try:
            duration = validate_wav_bytes(wav_path.read_bytes())
        except (OSError, ValueError) as exc:
            LOGGER.warning("Skipping invalid XTTS speaker %s: %s", wav_path.name, exc)
            continue
        stem = wav_path.stem
        speakers.append(
            XttsSpeaker(
                id=stem,
                name=stem.replace("_", " "),
                wav_path=wav_path,
                size_bytes=wav_path.stat().st_size,
                duration_seconds=duration,
            )
        )
    return speakers


def resolve_xtts_speaker(xtts_dir: Path, speaker_id: str) -> XttsSpeaker:
    """Find a reference speaker WAV by ID."""
    for speaker in list_xtts_speakers(xtts_dir):
        if speaker.id == speaker_id:
            return speaker
    raise FileNotFoundError(f"XTTS speaker not found: {speaker_id}")


def save_xtts_speaker(
    xtts_dir: Path,
    filename: str,
    wav_bytes: bytes,
    max_bytes: int,
) -> XttsSpeaker:
    """Validate and save an uploaded reference WAV for XTTS-v2 cloning."""
    if len(wav_bytes) > max_bytes:
        raise ValueError(f"Reference WAV exceeds size limit ({max_bytes} bytes)")

    duration = validate_wav_bytes(wav_bytes)
    speaker_id = sanitize_wav_id(filename)
    xtts_dir.mkdir(parents=True, exist_ok=True)
    dest = xtts_dir / f"{speaker_id}.wav"
    dest.write_bytes(wav_bytes)
    LOGGER.info("Saved XTTS reference speaker '%s' (%.2fs)", speaker_id, duration)
    return resolve_xtts_speaker(xtts_dir, speaker_id)


def _import_xtts_cls() -> Any:
    """Import Coqui TTS class lazily."""
    from TTS.api import TTS

    return TTS


class XttsSynthesizer:
    """Lazy-loading Coqui XTTS-v2 synthesizer for offline voice cloning."""

    def __init__(self) -> None:
        self._model: Any = None

    def load_model(self) -> Any:
        """Load and cache the XTTS-v2 model on CPU."""
        if not is_xtts_available():
            raise XttsError(
                "Offline XTTS-v2 (coqui-tts + torchaudio) kurulu değil. "
                "Kurmak için: uv sync"
            )
        if self._model is not None:
            return self._model

        tts_cls = _import_xtts_cls()
        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        LOGGER.info("Loading Coqui XTTS-v2 model on CPU...")
        self._model = tts_cls(XTTS_MODEL_NAME)
        return self._model

    def synthesize_wav(
        self,
        speaker: XttsSpeaker,
        text: str,
        language: str = "tr",
    ) -> bytes:
        """Synthesize text cloned from speaker.wav_path into WAV bytes."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Announcement text must not be empty")

        model = self.load_model()
        lang = language.strip().lower() or "tr"
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "xtts_out.wav"
            model.tts_to_file(
                text=cleaned,
                speaker_wav=str(speaker.wav_path),
                language=lang,
                file_path=str(out_path),
            )
            if not out_path.is_file():
                raise XttsError("XTTS-v2 çıktı dosyası oluşturamadı.")
            return out_path.read_bytes()
