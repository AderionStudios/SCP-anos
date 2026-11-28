"""Unit tests for scp_anons.kokoro_tts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import scp_anons.kokoro_tts as kokoro_module
from scp_anons.kokoro_tts import (
    KokoroError,
    KokoroSynthesizer,
    encode_mono_float_wav,
    infer_lang_code,
    is_kokoro_available,
    list_kokoro_voices,
    resolve_kokoro_voice,
    save_kokoro_voice,
)


def test_infer_lang_code() -> None:
    """Standard Kokoro voice prefixes should map to KPipeline lang codes."""
    assert infer_lang_code("am_santa") == "a"
    assert infer_lang_code("bm_george") == "b"
    assert infer_lang_code("ff_siwis") == "f"
    assert infer_lang_code("custom_voice") == "a"


def test_save_list_and_resolve_kokoro_voices(tmp_path: Path) -> None:
    """Kokoro .pt files should be saved, listed, and resolved cleanly."""
    assert list_kokoro_voices(tmp_path / "missing") == []

    saved = save_kokoro_voice(tmp_path, "am_santa.pt", b"FAKE_PT_DATA", max_bytes=1024)
    assert saved.id == "am_santa"
    assert saved.lang_code == "a"
    public = saved.to_public_dict()
    assert "pt_path" not in public
    assert public["id"] == "am_santa"

    assert [v.id for v in list_kokoro_voices(tmp_path)] == ["am_santa"]
    assert resolve_kokoro_voice(tmp_path, "am_santa").id == "am_santa"

    with pytest.raises(FileNotFoundError):
        resolve_kokoro_voice(tmp_path, "missing")

    with pytest.raises(ValueError, match=r"\.pt"):
        save_kokoro_voice(tmp_path, "bad.onnx", b"x", max_bytes=100)
    with pytest.raises(ValueError, match="empty"):
        save_kokoro_voice(tmp_path, "empty.pt", b"", max_bytes=100)
    with pytest.raises(ValueError, match="size limit"):
        save_kokoro_voice(tmp_path, "big.pt", b"x" * 200, max_bytes=100)


def test_encode_mono_float_wav() -> None:
    """Encoding float audio should produce valid RIFF/WAV bytes."""
    wav_bytes = encode_mono_float_wav(np.zeros(240, dtype=np.float32), 24000)
    assert wav_bytes.startswith(b"RIFF")


def test_kokoro_synthesizer_with_mocked_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KokoroSynthesizer should cache pipelines, synthesize WAV, and handle errors."""
    monkeypatch.setattr(kokoro_module.importlib.util, "find_spec", lambda _name: None)
    assert is_kokoro_available() is False

    voice = save_kokoro_voice(tmp_path, "am_santa.pt", b"PT", max_bytes=1024)
    synth = KokoroSynthesizer()
    with pytest.raises(KokoroError, match="uv sync"):
        synth.synthesize_wav(voice, "Ho ho ho.")

    monkeypatch.setattr(
        kokoro_module.importlib.util, "find_spec", lambda _name: object()
    )
    assert is_kokoro_available() is True

    created_langs: list[str] = []

    class _FakePipeline:
        def __init__(self, lang_code: str) -> None:
            created_langs.append(lang_code)

        def __call__(self, text: str, voice: str) -> list[tuple[str, str, Any]]:
            if text == "EMPTY":
                return []
            return [("gs", "ps", np.zeros(1200, dtype=np.float32))]

    monkeypatch.setattr(kokoro_module, "_import_kpipeline", lambda: _FakePipeline)

    wav1 = synth.synthesize_wav(voice, "Attention all personnel.")
    wav2 = synth.synthesize_wav(voice, "Breach detected.")
    assert wav1.startswith(b"RIFF")
    assert wav2.startswith(b"RIFF")
    assert created_langs == ["a"]

    with pytest.raises(ValueError, match="empty"):
        synth.synthesize_wav(voice, "   ")

    with pytest.raises(KokoroError, match="sentez"):
        synth.synthesize_wav(voice, "EMPTY")
