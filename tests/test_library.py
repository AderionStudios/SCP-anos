"""Unit tests for scp_anons.library."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest

from scp_anons.library import (
    delete_saved_wav,
    list_saved_wavs,
    resolve_saved_wav,
    sanitize_wav_id,
    save_wav_to_library,
    validate_wav_bytes,
)


def _make_valid_wav(frames: int = 2205) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def test_sanitize_and_validate_wav() -> None:
    """Valid WAV bytes and names should pass; corrupt/empty should fail."""
    assert sanitize_wav_id("omega-1_sektor4.wav") == "omega-1_sektor4"
    with pytest.raises(ValueError, match="Invalid WAV name"):
        sanitize_wav_id("...")

    assert validate_wav_bytes(_make_valid_wav(22050)) == 1.0
    with pytest.raises(ValueError, match="empty"):
        validate_wav_bytes(b"")
    with pytest.raises(ValueError, match="Invalid WAV"):
        validate_wav_bytes(b"NOT_A_WAV")
    with pytest.raises(ValueError, match="no audio frames"):
        validate_wav_bytes(_make_valid_wav(0))


def test_save_list_resolve_and_delete_library_wav(tmp_path: Path) -> None:
    """Library CRUD should save, list, resolve, and delete WAV files safely."""
    assert list_saved_wavs(tmp_path / "missing") == []

    wav_bytes = _make_valid_wav(11025)
    saved = save_wav_to_library(
        tmp_path, "omega1_entry.wav", wav_bytes, max_bytes=100000
    )
    assert saved.id == "omega1_entry"
    assert saved.duration_seconds == 0.5
    assert saved.to_public_dict()["filename"] == "omega1_entry.wav"

    # Corrupt file in folder should be skipped cleanly.
    (tmp_path / "broken.wav").write_bytes(b"corrupt")
    listed = list_saved_wavs(tmp_path)
    assert [item.id for item in listed] == ["omega1_entry"]

    assert resolve_saved_wav(tmp_path, "omega1_entry").is_file()
    delete_saved_wav(tmp_path, "omega1_entry")
    with pytest.raises(FileNotFoundError):
        resolve_saved_wav(tmp_path, "omega1_entry")

    with pytest.raises(ValueError, match="size limit"):
        save_wav_to_library(tmp_path, "big.wav", wav_bytes, max_bytes=10)
