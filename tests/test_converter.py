"""Unit tests for scp_anons.converter."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import scp_anons.converter as converter_module
from scp_anons.converter import (
    ConversionError,
    convert_checkpoint_to_onnx,
    is_conversion_available,
    is_convertible_extension,
)


def test_is_convertible_extension() -> None:
    """Only .pt and .ckpt filenames should be treated as convertible."""
    assert is_convertible_extension("voice.pt") is True
    assert is_convertible_extension("voice.CKPT") is True
    assert is_convertible_extension("voice.onnx") is False
    assert is_convertible_extension("voice.json") is False


def test_is_conversion_available_checks_torch_and_lightning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """is_conversion_available requires both torch and lightning specs."""
    monkeypatch.setattr(
        converter_module.importlib.util,
        "find_spec",
        lambda name: object() if name in {"torch", "lightning"} else None,
    )
    assert is_conversion_available() is True

    monkeypatch.setattr(
        converter_module.importlib.util,
        "find_spec",
        lambda name: object() if name == "torch" else None,
    )
    assert is_conversion_available() is False


def test_convert_checkpoint_requires_optional_deps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing torch/lightning must raise ConversionError with install hint."""
    monkeypatch.setattr(converter_module, "is_conversion_available", lambda: False)
    with pytest.raises(ConversionError, match="uv sync --extra convert"):
        convert_checkpoint_to_onnx(tmp_path / "a.ckpt", tmp_path / "a.onnx")


def test_convert_checkpoint_success_and_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """convert_checkpoint_to_onnx should handle success, non-zero exit, and empty."""
    monkeypatch.setattr(converter_module, "is_conversion_available", lambda: True)
    ckpt = tmp_path / "voice.ckpt"
    ckpt.write_bytes(b"FAKE_CKPT")
    out_onnx = tmp_path / "voice.onnx"

    def _fake_success(
        command: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> SimpleNamespace:
        assert "piper.train.export_onnx" in command
        out_onnx.write_bytes(b"FAKE_ONNX_DATA")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_success)
    result = convert_checkpoint_to_onnx(ckpt, out_onnx)
    assert result == out_onnx

    def _fake_fail(
        command: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout="", stderr="invalid checkpoint")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    with pytest.raises(ConversionError, match="invalid checkpoint"):
        convert_checkpoint_to_onnx(ckpt, out_onnx)

    def _fake_empty_out(
        command: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> SimpleNamespace:
        out_onnx.unlink(missing_ok=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_empty_out)
    with pytest.raises(ConversionError, match="geçerli .onnx"):
        convert_checkpoint_to_onnx(ckpt, out_onnx)
