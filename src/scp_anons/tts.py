"""Piper ONNX voice loading and WAV synthesis wrapper."""

from __future__ import annotations

import io
import logging
import wave
from pathlib import Path
from typing import Any

from scp_anons.models import VoiceModel

LOGGER = logging.getLogger(__name__)


def _import_piper_voice() -> Any:
    """Import PiperVoice lazily so non-TTS tests do not require ONNX runtime."""
    from piper.voice import PiperVoice

    return PiperVoice


class PiperSynthesizer:
    """Cache-backed Piper TTS synthesizer for .onnx voice models."""

    def __init__(self) -> None:
        self._cache: dict[Path, Any] = {}

    def load_voice(self, model: VoiceModel) -> Any:
        """Load a PiperVoice instance from disk or return the cached instance."""
        cached = self._cache.get(model.onnx_path)
        if cached is not None:
            return cached

        piper_voice_cls = _import_piper_voice()
        LOGGER.info("Loading Piper ONNX model: %s", model.id)
        voice = piper_voice_cls.load(
            str(model.onnx_path),
            config_path=str(model.config_path),
        )
        self._cache[model.onnx_path] = voice
        return voice

    def synthesize_wav(self, model: VoiceModel, text: str) -> bytes:
        """Synthesize text into raw 16-bit PCM WAV bytes."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Announcement text must not be empty")

        voice = self.load_voice(model)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            if hasattr(voice, "synthesize_wav"):
                voice.synthesize_wav(cleaned, wav_file)
            else:
                voice.synthesize(cleaned, wav_file)
        LOGGER.debug(
            "Synthesized %d chars with model '%s'",
            len(cleaned),
            model.id,
        )
        return buffer.getvalue()
