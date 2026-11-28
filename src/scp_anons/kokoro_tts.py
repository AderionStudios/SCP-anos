"""Kokoro-82M .pt voice management and synthesis wrapper."""

from __future__ import annotations

import importlib.util
import io
import logging
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scp_anons.models import build_display_name, sanitize_model_stem

LOGGER = logging.getLogger(__name__)

KOKORO_SAMPLE_RATE = 24000
LANG_PREFIX_MAP: dict[str, str] = {
    "a": "a",  # American English
    "b": "b",  # British English
    "e": "e",  # Spanish
    "f": "f",  # French
    "h": "h",  # Hindi
    "i": "i",  # Italian
    "j": "j",  # Japanese
    "p": "p",  # Portuguese
    "z": "z",  # Mandarin Chinese
}


class KokoroError(RuntimeError):
    """Raised when Kokoro-82M synthesis cannot run."""


@dataclass(frozen=True)
class KokoroVoice:
    """Metadata describing a local Kokoro-82M .pt voice embedding."""

    id: str
    name: str
    pt_path: Path
    lang_code: str
    size_bytes: int

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize public fields safe to return over HTTP."""
        data = asdict(self)
        data.pop("pt_path")
        return data


def is_kokoro_available() -> bool:
    """Return True when the optional kokoro package is installed."""
    return importlib.util.find_spec("kokoro") is not None


def infer_lang_code(voice_id: str) -> str:
    """Infer Kokoro KPipeline lang_code from a standard voice prefix (e.g. am_santa)."""
    lowered = voice_id.lower()
    if len(lowered) >= 2 and lowered[0] in LANG_PREFIX_MAP and lowered[1] in {"f", "m"}:
        return LANG_PREFIX_MAP[lowered[0]]
    return "a"


def list_kokoro_voices(kokoro_dir: Path) -> list[KokoroVoice]:
    """Discover all .pt Kokoro voice embedding files in kokoro_dir."""
    if not kokoro_dir.is_dir():
        return []

    voices: list[KokoroVoice] = []
    for pt_path in sorted(kokoro_dir.glob("*.pt")):
        stem = pt_path.stem
        voices.append(
            KokoroVoice(
                id=stem,
                name=build_display_name(stem),
                pt_path=pt_path,
                lang_code=infer_lang_code(stem),
                size_bytes=pt_path.stat().st_size,
            )
        )
    return voices


def resolve_kokoro_voice(kokoro_dir: Path, voice_id: str) -> KokoroVoice:
    """Find a single installed Kokoro .pt voice by ID."""
    for voice in list_kokoro_voices(kokoro_dir):
        if voice.id == voice_id:
            return voice
    raise FileNotFoundError(f"Kokoro voice not found: {voice_id}")


def save_kokoro_voice(
    kokoro_dir: Path,
    filename: str,
    data: bytes,
    max_bytes: int,
) -> KokoroVoice:
    """Validate and save an uploaded Kokoro .pt voice embedding."""
    if not filename.endswith(".pt"):
        raise ValueError("Kokoro voice file must end with .pt")

    stem = sanitize_model_stem(filename)
    if not data:
        raise ValueError("Kokoro .pt voice file is empty")
    if len(data) > max_bytes:
        raise ValueError(f"Voice file exceeds size limit ({max_bytes} bytes)")

    kokoro_dir.mkdir(parents=True, exist_ok=True)
    dest = kokoro_dir / f"{stem}.pt"
    dest.write_bytes(data)
    LOGGER.info("Saved Kokoro voice '%s' (%d bytes)", stem, len(data))
    return resolve_kokoro_voice(kokoro_dir, stem)


def _import_kpipeline() -> Any:
    """Import Kokoro KPipeline lazily."""
    from kokoro import KPipeline

    return KPipeline


def encode_mono_float_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode a 1D float32 numpy array in [-1, 1] into 16-bit mono PCM WAV bytes."""
    clipped = np.clip(samples.astype(np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


class KokoroSynthesizer:
    """Cache-backed Kokoro-82M synthesizer for .pt voice embeddings."""

    def __init__(self) -> None:
        self._pipelines: dict[str, Any] = {}

    def load_pipeline(self, lang_code: str) -> Any:
        """Load or return a cached KPipeline for lang_code."""
        if not is_kokoro_available():
            raise KokoroError("Kokoro-82M paketi kurulu değil. Kurmak için: uv sync")
        cached = self._pipelines.get(lang_code)
        if cached is not None:
            return cached

        pipeline_cls = _import_kpipeline()
        LOGGER.info("Loading Kokoro-82M pipeline (lang_code=%s)", lang_code)
        pipeline = pipeline_cls(lang_code=lang_code)
        self._pipelines[lang_code] = pipeline
        return pipeline

    def synthesize_wav(self, voice: KokoroVoice, text: str) -> bytes:
        """Synthesize text using a Kokoro .pt voice into 24 kHz PCM WAV bytes."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Announcement text must not be empty")

        pipeline = self.load_pipeline(voice.lang_code)
        chunks: list[np.ndarray] = []
        for _gs, _ps, audio in pipeline(cleaned, voice=str(voice.pt_path)):
            if audio is not None:
                chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))

        if not chunks:
            raise KokoroError("Kokoro-82M sentez çıktısı üretemedi.")

        combined = np.concatenate(chunks)
        LOGGER.debug("Synthesized %d samples with Kokoro '%s'", combined.size, voice.id)
        return encode_mono_float_wav(combined, KOKORO_SAMPLE_RATE)
