"""Unit and integration tests for built-in RVC engine and RVC model management."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
import torch

from scp_anons.rvc_arch import RvcSynthesizer
from scp_anons.rvc_client import (
    RvcClient,
    RvcError,
    get_rvc_api_url,
    is_rvc_configured,
    list_local_rvc_models,
    list_rvc_models,
    resolve_local_rvc_model,
    sanitize_rvc_stem,
    save_rvc_model,
)
from scp_anons.rvc_engine import BuiltinRvcEngine, extract_f0_yin


def _make_wav_bytes(duration_s: float = 0.4, sr: int = 22050) -> bytes:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    pcm = (0.4 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_rvc_config(sr: int = 40000) -> list[Any]:
    return [
        1025,
        32,
        192,
        192,
        768,
        2,
        6,
        3,
        0,
        "1",
        [3, 7, 11],
        [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        [10, 10, 2, 2],
        512,
        [16, 16, 4, 4],
        109,
        256,
        sr,
    ]


def test_rvc_url_validation_and_configured_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RVC_API_URL must validate http/https schemes and report configuration."""
    monkeypatch.delenv("RVC_API_URL", raising=False)
    assert get_rvc_api_url() == ""
    assert is_rvc_configured() is False

    monkeypatch.setenv("RVC_API_URL", "http://rvc-sidecar:5050/")
    assert get_rvc_api_url() == "http://rvc-sidecar:5050"
    assert is_rvc_configured() is True

    with pytest.raises(ValueError, match="http://"):
        get_rvc_api_url("ftp://bad-scheme")
    assert is_rvc_configured("ftp://bad-scheme") is False


def test_list_rvc_models_online_and_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """list_rvc_models should parse sidecar models and degrade gracefully offline."""
    monkeypatch.delenv("RVC_API_URL", raising=False)
    assert list_rvc_models() == []

    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_a, **_k: SimpleNamespace(
            status_code=200, json=lambda: {"models": ["cassie_v2", "commander"]}
        ),
    )
    assert list_rvc_models("http://rvc:5050") == ["cassie_v2", "commander"]


def test_rvc_client_convert_success_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RvcClient should validate inputs and handle sidecar responses."""
    monkeypatch.delenv("RVC_API_URL", raising=False)
    client = RvcClient()

    with pytest.raises(ValueError, match="empty"):
        client.convert_wav(b"", "cassie")
    with pytest.raises(ValueError, match="model name"):
        client.convert_wav(b"RIFF_WAV", "   ")
    with pytest.raises(ValueError, match="pitch"):
        client.convert_wav(b"RIFF_WAV", "cassie", pitch_shift=24)
    with pytest.raises(RvcError, match="RVC_API_URL"):
        client.convert_wav(b"RIFF_WAV", "cassie")

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_a, **_k: SimpleNamespace(
            status_code=200, content=b"RIFF_CONVERTED", text=""
        ),
    )
    out = client.convert_wav(
        b"RIFF_IN",
        "cassie_v2",
        pitch_shift=-3,
        api_url="http://rvc-sidecar:5050",
    )
    assert out == b"RIFF_CONVERTED"


def test_local_rvc_model_upload_and_listing(tmp_path: Path) -> None:
    """Uploading .pth (+ optional .index) should store, list, and resolve models."""
    assert list_local_rvc_models(tmp_path / "missing") == []
    assert sanitize_rvc_stem("cassie_v2.pth") == "cassie_v2"
    assert sanitize_rvc_stem("cassie_v2.index") == "cassie_v2"

    for bad in ("../evil.pth", "dir/a.pth", "model.bin", "..pth"):
        with pytest.raises(ValueError):
            sanitize_rvc_stem(bad)

    saved = save_rvc_model(
        rvc_dir=tmp_path,
        pth_name="cassie_v2.pth",
        pth_bytes=b"PTH_WEIGHTS",
        max_bytes=1024,
        index_name="cassie_v2.index",
        index_bytes=b"INDEX_DATA",
    )
    assert saved["id"] == "cassie_v2"
    assert saved["has_index"] is True
    assert list_local_rvc_models(tmp_path) == ["cassie_v2"]
    assert resolve_local_rvc_model(tmp_path, "cassie_v2").name == "cassie_v2.pth"

    with pytest.raises(FileNotFoundError):
        resolve_local_rvc_model(tmp_path, "missing")
    with pytest.raises(ValueError, match="empty"):
        resolve_local_rvc_model(tmp_path, "  ")
    with pytest.raises(ValueError, match=r"\.pth"):
        save_rvc_model(tmp_path, "bad.bin", b"x", max_bytes=100)
    with pytest.raises(ValueError, match="empty"):
        save_rvc_model(tmp_path, "empty.pth", b"", max_bytes=100)
    with pytest.raises(ValueError, match="size limit"):
        save_rvc_model(tmp_path, "big.pth", b"x" * 200, max_bytes=100)


def test_builtin_rvc_arch_and_engine_inference(tmp_path: Path) -> None:
    """BuiltinRvcEngine should load synthetic RVC v2/v1 .pth and output WAV."""
    t = np.linspace(0.0, 0.3, 4800, endpoint=False)
    audio_16k = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    f0_coarse, f0_val = extract_f0_yin(audio_16k, pitch_shift=-2)
    assert f0_coarse.min() >= 1
    assert f0_coarse.max() <= 255
    assert f0_val.shape == f0_coarse.shape

    # Test both f0=True (v2) and f0=False (v1) pure-PyTorch architectures.
    cfg = _make_rvc_config(sr=32000)
    synth_v2 = RvcSynthesizer(config=cfg, version="v2", f0=True)
    synth_v1 = RvcSynthesizer(config=cfg, version="v1", f0=False)

    # Verify real RVC .pth state_dict layout (interleaved Flip, rel-pos, plain pre/post)
    sd_keys = set(synth_v2.state_dict().keys())
    assert "flow.flows.6.pre.weight" in sd_keys
    assert "enc_p.encoder.attn_layers.0.emb_rel_k" in sd_keys
    assert "dec.conv_pre.weight" in sd_keys
    assert "dec.conv_post.weight" in sd_keys

    pth_path = tmp_path / "test_v2.pth"
    torch.save(
        {
            "weight": synth_v2.state_dict(),
            "config": cfg,
            "f0": 1,
            "version": "v2",
        },
        pth_path,
    )

    with torch.no_grad():
        plain_out = synth_v1.infer(
            torch.randn(1, 10, 256),
            torch.LongTensor([10]),
            None,
            None,
            torch.LongTensor([0]),
        )
    assert plain_out.shape[0] == 1

    class _FakeHubert:
        def __init__(self) -> None:
            self.final_proj = torch.nn.Linear(768, 256)

        def __call__(self, x: torch.Tensor, output_hidden_states: bool = True) -> Any:
            assert output_hidden_states is True
            frames = max(1, x.shape[1] // 320)
            hidden = torch.randn(1, frames, 768)
            return SimpleNamespace(
                last_hidden_state=hidden,
                hidden_states=[hidden] * 10,
            )

    engine = BuiltinRvcEngine()
    engine._hubert = _FakeHubert()

    wav_in = _make_wav_bytes(duration_s=0.3)
    wav_out = engine.convert_wav(wav_in, pth_path, pitch_shift=-3)
    assert wav_out.startswith(b"RIFF")

    # Also verify RVC v1 (256-dim via final_proj) end-to-end.
    pth_v1_path = tmp_path / "test_v1.pth"
    torch.save(
        {
            "weight": synth_v1.state_dict(),
            "config": cfg,
            "f0": 0,
            "version": "v1",
        },
        pth_v1_path,
    )
    wav_out_v1 = engine.convert_wav(wav_in, pth_v1_path, pitch_shift=0)
    assert wav_out_v1.startswith(b"RIFF")

    with pytest.raises(ValueError, match="empty"):
        engine.convert_wav(b"", pth_path)
    with pytest.raises(ValueError, match="pitch"):
        engine.convert_wav(wav_in, pth_path, pitch_shift=99)
    with pytest.raises(FileNotFoundError):
        engine.convert_wav(wav_in, tmp_path / "missing.pth")
