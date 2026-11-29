"""Unit tests for scp_anons.cloud_tts (Gemini TTS and ElevenLabs)."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import scp_anons.cloud_tts as cloud_module
from scp_anons.cloud_tts import (
    CloudTTSError,
    ElevenLabsSynthesizer,
    GeminiTTSSynthesizer,
    list_elevenlabs_voices,
    list_gemini_voices,
    wrap_pcm16_as_wav,
)


def test_curated_cloud_voices_and_pcm_wrap() -> None:
    """Curated voice lists and PCM-to-WAV wrapping should work cleanly."""
    assert len(list_gemini_voices()) >= 4
    assert list_gemini_voices()[0].to_public_dict()["id"] == "Charon"
    assert len(list_elevenlabs_voices()) >= 2

    wav = wrap_pcm16_as_wav(b"\x00\x00" * 120)
    assert wav.startswith(b"RIFF")
    with pytest.raises(CloudTTSError, match="boş"):
        wrap_pcm16_as_wav(b"")


def test_gemini_synthesizer_success_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """GeminiTTSSynthesizer should require key, parse inline PCM, and handle HTTP."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    synth = GeminiTTSSynthesizer()

    with pytest.raises(ValueError, match="empty"):
        synth.synthesize_wav("Charon", "   ")
    with pytest.raises(CloudTTSError, match="GEMINI_API_KEY"):
        synth.synthesize_wav("Charon", "Dikkat.")

    pcm_b64 = base64.b64encode(b"\x00\x00" * 240).decode("ascii")

    def _fake_post_ok(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/L16;rate=24000",
                                        "data": pcm_b64,
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", _fake_post_ok)
    wav = synth.synthesize_wav(
        "Charon",
        "Dikkat, ihlal var.",
        api_key="test-key",
        style_prompt="Ciddi oku:",
    )
    assert wav.startswith(b"RIFF")

    def _fake_post_err(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(status_code=401, text="invalid key", json=dict)

    monkeypatch.setattr(httpx, "post", _fake_post_err)
    with pytest.raises(CloudTTSError, match="HTTP 401"):
        synth.synthesize_wav("Charon", "Test", api_key="bad")


def test_elevenlabs_synthesizer_success_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ElevenLabsSynthesizer should require key, decode MP3, and handle HTTP."""
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    synth = ElevenLabsSynthesizer()

    with pytest.raises(ValueError, match="empty"):
        synth.synthesize_wav("voice1", "  ")
    with pytest.raises(CloudTTSError, match="ELEVENLABS_API_KEY"):
        synth.synthesize_wav("voice1", "Test")

    dummy_wav = wrap_pcm16_as_wav(b"\x00\x00" * 100)
    monkeypatch.setattr(cloud_module, "decode_mp3_to_wav", lambda _b: dummy_wav)
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_a, **_k: SimpleNamespace(status_code=200, content=b"MP3", text=""),
    )
    assert synth.synthesize_wav("voice1", "Test", api_key="el-key") == dummy_wav

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_a, **_k: SimpleNamespace(status_code=403, content=b"", text="denied"),
    )
    with pytest.raises(CloudTTSError, match="HTTP 403"):
        synth.synthesize_wav("voice1", "Test", api_key="el-key")
