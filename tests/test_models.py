"""Unit tests for scp_anons.models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import scp_anons.models as models_module
from scp_anons.models import (
    build_display_name,
    list_voice_models,
    read_model_metadata,
    resolve_voice_model,
    sanitize_model_stem,
    save_or_convert_uploaded_model,
    save_uploaded_model,
)

SAMPLE_CONFIG = json.dumps(
    {
        "num_symbols": 256,
        "language": {"code": "tr_TR"},
        "audio": {"sample_rate": 22050},
    }
).encode("utf-8")


def test_sanitize_model_stem_valid_and_invalid() -> None:
    """sanitize_model_stem should accept safe names and reject traversal."""
    assert sanitize_model_stem("tr_TR-fahrettin-medium.onnx") == (
        "tr_TR-fahrettin-medium"
    )
    assert sanitize_model_stem("tr_TR-fahrettin-medium.onnx.json") == (
        "tr_TR-fahrettin-medium"
    )

    for bad_name in (
        "../evil.onnx",
        "dir/model.onnx",
        "model.txt",
        "bad name!.onnx",
        "..onnx",
    ):
        with pytest.raises(ValueError):
            sanitize_model_stem(bad_name)


def test_read_model_metadata_variants(tmp_path: Path) -> None:
    """read_model_metadata should handle dict language, string language, and errors."""
    cfg1 = tmp_path / "m1.onnx.json"
    cfg1.write_bytes(SAMPLE_CONFIG)
    assert read_model_metadata(cfg1) == ("tr_TR", 22050)

    cfg2 = tmp_path / "m2.onnx.json"
    cfg2.write_text(json.dumps({"language": "en_US"}), encoding="utf-8")
    assert read_model_metadata(cfg2) == ("en_US", 22050)

    cfg_bad = tmp_path / "bad.onnx.json"
    cfg_bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        read_model_metadata(cfg_bad)


def test_build_display_name() -> None:
    """Underscores and hyphens should become spaces."""
    assert build_display_name("tr_TR-fahrettin-medium") == "tr TR fahrettin medium"


def test_save_list_and_resolve_models(tmp_path: Path) -> None:
    """Uploaded models should be saved, discoverable, and resolvable."""
    assert list_voice_models(tmp_path / "missing") == []

    saved = save_uploaded_model(
        models_dir=tmp_path,
        onnx_name="tr_TR-test.onnx",
        onnx_bytes=b"FAKE_ONNX_PAYLOAD",
        config_name="tr_TR-test.onnx.json",
        config_bytes=SAMPLE_CONFIG,
        max_bytes=1024,
    )
    assert saved.id == "tr_TR-test"
    assert saved.language == "tr_TR"
    public = saved.to_public_dict()
    assert "onnx_path" not in public
    assert public["id"] == "tr_TR-test"

    # Orphan .onnx and corrupt .onnx.json should be skipped cleanly.
    (tmp_path / "orphan.onnx").write_bytes(b"data")
    (tmp_path / "corrupt.onnx").write_bytes(b"data")
    (tmp_path / "corrupt.onnx.json").write_text("{bad json", encoding="utf-8")

    listed = list_voice_models(tmp_path)
    assert [m.id for m in listed] == ["tr_TR-test"]
    assert resolve_voice_model(tmp_path, "tr_TR-test").id == "tr_TR-test"

    with pytest.raises(FileNotFoundError):
        resolve_voice_model(tmp_path, "does_not_exist")


def test_save_uploaded_model_validation_errors(tmp_path: Path) -> None:
    """Invalid uploads must raise ValueError with clear reasons."""
    with pytest.raises(ValueError, match=r"\.onnx"):
        save_uploaded_model(tmp_path, "a.bin", b"x", "a.onnx.json", SAMPLE_CONFIG, 100)

    with pytest.raises(ValueError, match=r"\.onnx\.json"):
        save_uploaded_model(tmp_path, "a.onnx", b"x", "a.json", SAMPLE_CONFIG, 100)

    with pytest.raises(ValueError, match="same stem"):
        save_uploaded_model(tmp_path, "a.onnx", b"x", "b.onnx.json", SAMPLE_CONFIG, 100)

    with pytest.raises(ValueError, match="empty"):
        save_uploaded_model(tmp_path, "a.onnx", b"", "a.onnx.json", SAMPLE_CONFIG, 100)

    with pytest.raises(ValueError, match="size limit"):
        save_uploaded_model(
            tmp_path, "a.onnx", b"x" * 200, "a.onnx.json", SAMPLE_CONFIG, 100
        )

    with pytest.raises(ValueError, match="Invalid"):
        save_uploaded_model(tmp_path, "a.onnx", b"x", "a.onnx.json", b"{bad", 100)

    with pytest.raises(ValueError, match="object"):
        save_uploaded_model(tmp_path, "a.onnx", b"x", "a.onnx.json", b"[]", 100)


def test_save_or_convert_checkpoint_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uploading .pt/.ckpt should invoke converter and save resulting .onnx."""

    def _fake_convert(ckpt_path: Path, output_onnx: Path) -> Path:
        assert ckpt_path.is_file()
        output_onnx.write_bytes(b"CONVERTED_ONNX")
        return output_onnx

    monkeypatch.setattr(models_module, "convert_checkpoint_to_onnx", _fake_convert)

    model, converted = save_or_convert_uploaded_model(
        models_dir=tmp_path,
        model_name="tr_TR-custom.ckpt",
        model_bytes=b"CKPT_DATA",
        config_name="tr_TR-custom.json",
        config_bytes=SAMPLE_CONFIG,
        max_bytes=1024,
    )
    assert converted is True
    assert model.id == "tr_TR-custom"
    assert (tmp_path / "tr_TR-custom.onnx").read_bytes() == b"CONVERTED_ONNX"
    assert (tmp_path / "tr_TR-custom.onnx.json").is_file()

    with pytest.raises(ValueError, match=r"\.onnx, \.pt, or \.ckpt"):
        save_or_convert_uploaded_model(
            tmp_path, "bad.bin", b"x", "bad.json", SAMPLE_CONFIG, 1024
        )
    with pytest.raises(ValueError, match=r"\.json"):
        save_or_convert_uploaded_model(
            tmp_path, "v.pt", b"x", "v.txt", SAMPLE_CONFIG, 1024
        )
    with pytest.raises(ValueError, match="same stem"):
        save_or_convert_uploaded_model(
            tmp_path, "v1.pt", b"x", "v2.json", SAMPLE_CONFIG, 1024
        )
    with pytest.raises(ValueError, match="empty"):
        save_or_convert_uploaded_model(
            tmp_path, "v.pt", b"", "v.json", SAMPLE_CONFIG, 1024
        )
    with pytest.raises(ValueError, match="size limit"):
        save_or_convert_uploaded_model(
            tmp_path, "v.pt", b"x" * 50, "v.json", SAMPLE_CONFIG, 10
        )
