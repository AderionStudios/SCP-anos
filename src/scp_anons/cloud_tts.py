"""Cloud neural TTS synthesizers for Gemini TTS and ElevenLabs."""

from __future__ import annotations

import base64
import io
import logging
import os
import wave
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from scp_anons.edge_tts_engine import decode_mp3_to_wav

LOGGER = logging.getLogger(__name__)

GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_TTS_MODEL}:generateContent"
)
ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1/text-to-speech"
ELEVENLABS_MODEL_ID = "eleven_multilingual_v2"
GEMINI_PCM_SAMPLE_RATE = 24000
HTTP_TIMEOUT_SECONDS = 45.0


class CloudTTSError(RuntimeError):
    """Raised when Gemini TTS or ElevenLabs synthesis fails."""


@dataclass(frozen=True)
class CloudVoice:
    """Metadata for a curated cloud TTS voice."""

    id: str
    name: str
    language: str

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize voice metadata for JSON API responses."""
        return asdict(self)


CURATED_GEMINI_VOICES: tuple[CloudVoice, ...] = (
    CloudVoice(id="Charon", name="Charon (Derin · Otoriter PA)", language="multi"),
    CloudVoice(id="Fenrir", name="Fenrir (Güçlü · Acil Durum)", language="multi"),
    CloudVoice(id="Orus", name="Orus (Sakin · Kurumsal)", language="multi"),
    CloudVoice(id="Kore", name="Kore (Net · Kadın)", language="multi"),
    CloudVoice(id="Aoede", name="Aoede (Doğal · Kadın)", language="multi"),
    CloudVoice(id="Puck", name="Puck (Dinamik · Erkek)", language="multi"),
)

CURATED_ELEVENLABS_VOICES: tuple[CloudVoice, ...] = (
    CloudVoice(
        id="pNInz6obpgDQGcFmaJgB",
        name="Adam (Derin · Erkek PA)",
        language="multi",
    ),
    CloudVoice(
        id="ErXwobaYiN019PkySvjV",
        name="Antoni (Net · Erkek)",
        language="multi",
    ),
    CloudVoice(
        id="21m00Tcm4TlvDq8ikWAM",
        name="Rachel (Sakin · Kadın)",
        language="multi",
    ),
    CloudVoice(
        id="EXAVITQu4vr4xnSDxMaL",
        name="Bella (Doğal · Kadın)",
        language="multi",
    ),
)


def list_gemini_voices() -> list[CloudVoice]:
    """Return curated Gemini TTS voices."""
    return list(CURATED_GEMINI_VOICES)


def list_elevenlabs_voices() -> list[CloudVoice]:
    """Return curated ElevenLabs multilingual voices."""
    return list(CURATED_ELEVENLABS_VOICES)


def wrap_pcm16_as_wav(
    pcm_bytes: bytes, sample_rate: int = GEMINI_PCM_SAMPLE_RATE
) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into a standard WAV container."""
    if not pcm_bytes:
        raise CloudTTSError("Bulut TTS boş PCM ses verisi döndürdü.")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return buffer.getvalue()


def _extract_gemini_audio_bytes(payload: dict[str, Any]) -> tuple[bytes, str]:
    """Extract inline audio bytes and mime type from a Gemini response payload."""
    candidates = payload.get("candidates") or []
    if not candidates:
        raise CloudTTSError("Gemini TTS geçerli ses adayı döndürmedi.")
    parts = candidates[0].get("content", {}).get("parts", [])
    for part in parts:
        inline = part.get("inlineData") or part.get("inline_data")
        if inline and inline.get("data"):
            raw = base64.b64decode(inline["data"])
            mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
            return raw, mime
    raise CloudTTSError("Gemini TTS yanıtında ses verisi bulunamadı.")


class GeminiTTSSynthesizer:
    """Synthesizer backed by Google Gemini TTS REST API."""

    def synthesize_wav(
        self,
        voice_name: str,
        text: str,
        api_key: str | None = None,
        style_prompt: str | None = None,
    ) -> bytes:
        """Synthesize text via Gemini TTS and return 16-bit PCM WAV bytes."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Announcement text must not be empty")

        resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not resolved_key:
            raise CloudTTSError(
                "Gemini API anahtarı gerekli (arayüzden girin veya GEMINI_API_KEY "
                "ortam değişkenini tanımlayın)."
            )

        prompt_text = (
            f"{style_prompt.strip()}\n\n{cleaned}"
            if style_prompt and style_prompt.strip()
            else cleaned
        )
        body = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": voice_name.strip()}
                    }
                },
            },
        }

        try:
            response = httpx.post(
                GEMINI_ENDPOINT,
                params={"key": resolved_key},
                json=body,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exc:
            raise CloudTTSError(f"Gemini TTS bağlantı hatası: {exc}") from exc

        if response.status_code >= 400:
            raise CloudTTSError(
                f"Gemini TTS hatası (HTTP {response.status_code}): "
                f"{response.text[:240]}"
            )

        raw_audio, mime_type = _extract_gemini_audio_bytes(response.json())
        if raw_audio.startswith(b"RIFF"):
            return raw_audio
        if "mp3" in mime_type.lower() or "mpeg" in mime_type.lower():
            return decode_mp3_to_wav(raw_audio)
        return wrap_pcm16_as_wav(raw_audio, GEMINI_PCM_SAMPLE_RATE)


class ElevenLabsSynthesizer:
    """Synthesizer backed by ElevenLabs Multilingual v2 REST API."""

    def synthesize_wav(
        self,
        voice_id: str,
        text: str,
        api_key: str | None = None,
    ) -> bytes:
        """Synthesize text via ElevenLabs and return 16-bit PCM WAV bytes."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Announcement text must not be empty")

        resolved_key = (api_key or os.environ.get("ELEVENLABS_API_KEY") or "").strip()
        if not resolved_key:
            raise CloudTTSError(
                "ElevenLabs API anahtarı gerekli (arayüzden girin veya "
                "ELEVENLABS_API_KEY ortam değişkenini tanımlayın)."
            )

        url = f"{ELEVENLABS_BASE_URL}/{voice_id.strip()}"
        headers = {
            "xi-api-key": resolved_key,
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
        }
        payload = {
            "text": cleaned,
            "model_id": ELEVENLABS_MODEL_ID,
            "voice_settings": {"stability": 0.65, "similarity_boost": 0.78},
        }

        try:
            response = httpx.post(
                url,
                headers=headers,
                json=payload,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exc:
            raise CloudTTSError(f"ElevenLabs bağlantı hatası: {exc}") from exc

        if response.status_code >= 400:
            raise CloudTTSError(
                f"ElevenLabs hatası (HTTP {response.status_code}): "
                f"{response.text[:240]}"
            )

        return decode_mp3_to_wav(response.content)
