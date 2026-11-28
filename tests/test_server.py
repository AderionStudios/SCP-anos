"""Integration tests for scp_anons.server and scp_anons.cli."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import scp_anons.cli as cli_module
from scp_anons.config import AppPaths
from scp_anons.models import VoiceModel
from scp_anons.server import create_app
from scp_anons.tts import PiperSynthesizer

SAMPLE_CONFIG = json.dumps(
    {"language": {"code": "tr_TR"}, "audio": {"sample_rate": 22050}}
).encode("utf-8")


def _make_wav_bytes() -> bytes:
    """Create a short valid 16-bit mono WAV payload."""
    t = np.linspace(0.0, 0.2, 4410, endpoint=False)
    pcm = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(pcm.tobytes())
    return buf.getvalue()


class _StubSynthesizer(PiperSynthesizer):
    """Deterministic test double for PiperSynthesizer."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        super().__init__()
        self._fail_with = fail_with

    def synthesize_wav(self, model: VoiceModel, text: str) -> bytes:
        if self._fail_with is not None:
            raise self._fail_with
        return _make_wav_bytes()


def _make_paths(tmp_path: Path) -> AppPaths:
    audio_dir = tmp_path / "assets" / "audio"
    audio_dir.mkdir(parents=True)
    chime_path = audio_dir / "intro_chime.wav"
    chime_path.write_bytes(_make_wav_bytes())
    (tmp_path / "src").mkdir()
    (tmp_path / "index.html").write_text(
        "<html><body>OK</body></html>", encoding="utf-8"
    )
    return AppPaths(
        project_root=tmp_path,
        models_dir=tmp_path / "models",
        audio_dir=audio_dir,
        chime_path=chime_path,
    )


def test_health_index_upload_list_and_synthesize(tmp_path: Path) -> None:
    """Full end-to-end API flow: health -> upload -> list -> synthesize."""
    paths = _make_paths(tmp_path)
    app = create_app(paths=paths, synthesizer=_StubSynthesizer())
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/api/models").json() == {"models": []}

    upload_resp = client.post(
        "/api/models/upload",
        files={
            "onnx_file": ("tr_TR-demo.onnx", b"ONNX_BYTES", "application/octet-stream"),
            "config_file": ("tr_TR-demo.onnx.json", SAMPLE_CONFIG, "application/json"),
        },
    )
    assert upload_resp.status_code == 201
    assert upload_resp.json()["model"]["id"] == "tr_TR-demo"

    models_resp = client.get("/api/models")
    assert len(models_resp.json()["models"]) == 1

    synth_resp = client.post(
        "/api/synthesize",
        json={
            "model_id": "tr_TR-demo",
            "text": "Dikkat, test anonsu.",
            "profile": "pa",
            "include_chime": True,
        },
    )
    assert synth_resp.status_code == 200
    assert synth_resp.headers["content-type"] == "audio/wav"
    assert synth_resp.content.startswith(b"RIFF")


def test_api_error_responses(tmp_path: Path) -> None:
    """API endpoints should return proper 400, 404, and 500 error codes."""
    paths = _make_paths(tmp_path)
    app = create_app(
        paths=paths,
        synthesizer=_StubSynthesizer(fail_with=RuntimeError("boom")),
    )
    client = TestClient(app)

    bad_upload = client.post(
        "/api/models/upload",
        files={
            "onnx_file": ("bad.txt", b"x", "text/plain"),
            "config_file": ("bad.onnx.json", SAMPLE_CONFIG, "application/json"),
        },
    )
    assert bad_upload.status_code == 400

    bad_profile = client.post(
        "/api/synthesize",
        json={"model_id": "x", "text": "hi", "profile": "nope"},
    )
    assert bad_profile.status_code == 400

    missing_model = client.post(
        "/api/synthesize",
        json={"model_id": "missing", "text": "hi", "profile": "pa"},
    )
    assert missing_model.status_code == 404

    # Upload a model then trigger RuntimeError -> 500
    client.post(
        "/api/models/upload",
        files={
            "onnx_file": ("m.onnx", b"ONNX", "application/octet-stream"),
            "config_file": ("m.onnx.json", SAMPLE_CONFIG, "application/json"),
        },
    )
    err_resp = client.post(
        "/api/synthesize",
        json={"model_id": "m", "text": "hi", "profile": "dry", "include_chime": False},
    )
    assert err_resp.status_code == 500

    # Uploading a .ckpt without torch/lightning should return 422
    ckpt_resp = client.post(
        "/api/models/upload",
        files={
            "onnx_file": ("voice.ckpt", b"CKPT", "application/octet-stream"),
            "config_file": ("voice.json", SAMPLE_CONFIG, "application/json"),
        },
    )
    assert ckpt_resp.status_code == 422


def test_cli_parser_and_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI main should parse arguments and invoke run_server."""
    called: list[tuple[str, int, bool]] = []

    def _fake_run(host: str, port: int, debug: bool) -> None:
        called.append((host, port, debug))

    monkeypatch.setattr(cli_module, "run_server", _fake_run)
    exit_code = cli_module.main(["--host", "0.0.0.0", "--port", "9001", "--debug"])
    assert exit_code == 0
    assert called == [("0.0.0.0", 9001, True)]
