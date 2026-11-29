"""Microsoft Edge-TTS neural voice synthesis wrapper (TR & EN)."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
import re
import subprocess
import wave
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

RATE_PATTERN = re.compile(r"^[+-]\d{1,2}%$")
PITCH_PATTERN = re.compile(r"^[+-]\d{1,2}Hz$")


class EdgeTTSError(RuntimeError):
    """Raised when Edge-TTS synthesis or MP3 decoding fails."""


@dataclass(frozen=True)
class EdgeVoice:
    """Metadata for a curated Microsoft Edge neural voice."""

    id: str
    name: str
    language: str

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize voice metadata for JSON API responses."""
        return asdict(self)


CURATED_EDGE_VOICES: tuple[EdgeVoice, ...] = (
    EdgeVoice(
        id="tr-TR-AhmetNeural",
        name="Ahmet Neural (Erkek · Önerilen PA)",
        language="tr-TR",
    ),
    EdgeVoice(
        id="tr-TR-EmelNeural",
        name="Emel Neural (Kadın)",
        language="tr-TR",
    ),
    EdgeVoice(
        id="en-US-AndrewNeural",
        name="Andrew Neural (US Male)",
        language="en-US",
    ),
    EdgeVoice(
        id="en-US-GuyNeural",
        name="Guy Neural (US Male)",
        language="en-US",
    ),
    EdgeVoice(
        id="en-US-AriaNeural",
        name="Aria Neural (US Female)",
        language="en-US",
    ),
    EdgeVoice(
        id="en-GB-RyanNeural",
        name="Ryan Neural (UK Male)",
        language="en-GB",
    ),
    EdgeVoice(
        id="en-GB-SoniaNeural",
        name="Sonia Neural (UK Female)",
        language="en-GB",
    ),
)


def is_edge_tts_available() -> bool:
    """Return True when the edge-tts package is installed."""
    return importlib.util.find_spec("edge_tts") is not None


def list_edge_voices() -> list[EdgeVoice]:
    """Return the curated list of Edge-TTS voices."""
    return list(CURATED_EDGE_VOICES)


def resolve_edge_voice(voice_id: str) -> EdgeVoice:
    """Look up a curated Edge-TTS voice by ID."""
    for voice in CURATED_EDGE_VOICES:
        if voice.id == voice_id:
            return voice
    raise FileNotFoundError(f"Edge-TTS voice not found: {voice_id}")


def _import_edge_tts() -> Any:
    """Import edge_tts lazily."""
    import edge_tts

    return edge_tts


def _encode_pcm_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono/stereo audio in [-1, 1] into 16-bit PCM WAV bytes."""
    clipped = np.clip(samples.astype(np.float32), -1.0, 1.0)
    if clipped.ndim == 2:
        clipped = clipped.mean(axis=1)
    pcm = (clipped * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def decode_mp3_to_wav(mp3_bytes: bytes) -> bytes:
    """Decode MP3 bytes from Edge-TTS into 16-bit PCM WAV bytes."""
    if not mp3_bytes:
        raise EdgeTTSError("Edge-TTS boş ses verisi döndürdü.")

    try:
        import soundfile as sf

        samples, sample_rate = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
        return _encode_pcm_wav(np.asarray(samples, dtype=np.float32), int(sample_rate))
    except Exception as sf_exc:
        LOGGER.debug("soundfile MP3 decode failed (%s), falling back to ffmpeg", sf_exc)

    completed = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-f",
            "wav",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "pipe:1",
        ],
        input=mp3_bytes,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        stderr_msg = completed.stderr.decode("utf-8", errors="replace").strip()
        raise EdgeTTSError(f"Edge-TTS MP3 çözümlenemedi: {stderr_msg}")
    return completed.stdout


def validate_edge_rate(rate: str) -> str:
    """Validate an Edge-TTS rate modifier such as '-10%' or '+0%'."""
    cleaned = rate.strip() or "+0%"
    if not RATE_PATTERN.match(cleaned):
        raise ValueError(f"Invalid Edge-TTS rate: {rate} (expected e.g. '-10%')")
    return cleaned


def validate_edge_pitch(pitch: str) -> str:
    """Validate an Edge-TTS pitch modifier such as '-8Hz' or '+0Hz'."""
    cleaned = pitch.strip() or "+0Hz"
    if not PITCH_PATTERN.match(cleaned):
        raise ValueError(f"Invalid Edge-TTS pitch: {pitch} (expected e.g. '-8Hz')")
    return cleaned


async def _stream_edge_mp3(
    voice_id: str,
    text: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> bytes:
    """Stream MP3 audio chunks asynchronously from Microsoft Edge-TTS."""
    edge_tts = _import_edge_tts()
    communicate = edge_tts.Communicate(text, voice=voice_id, rate=rate, pitch=pitch)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            chunks.append(bytes(chunk["data"]))
    return b"".join(chunks)


class EdgeTTSSynthesizer:
    """Synchronous wrapper around Microsoft Edge-TTS neural voices."""

    def synthesize_wav(
        self,
        voice: EdgeVoice,
        text: str,
        rate: str = "+0%",
        pitch: str = "+0Hz",
    ) -> bytes:
        """Synthesize text using an Edge-TTS neural voice into 16-bit PCM WAV bytes."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Announcement text must not be empty")
        safe_rate = validate_edge_rate(rate)
        safe_pitch = validate_edge_pitch(pitch)
        if not is_edge_tts_available():
            raise EdgeTTSError("edge-tts paketi kurulu değil. Kurmak için: uv sync")

        try:
            mp3_bytes = asyncio.run(
                _stream_edge_mp3(voice.id, cleaned, rate=safe_rate, pitch=safe_pitch)
            )
        except Exception as exc:
            raise EdgeTTSError(f"Edge-TTS bağlantı/sentez hatası: {exc}") from exc

        LOGGER.debug(
            "Synthesized %d MP3 bytes with Edge-TTS '%s' (rate=%s, pitch=%s)",
            len(mp3_bytes),
            voice.id,
            safe_rate,
            safe_pitch,
        )
        return decode_mp3_to_wav(mp3_bytes)
