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
from scp_anons.edge_tts_engine import EdgeTTSError, EdgeTTSSynthesizer, EdgeVoice
from scp_anons.kokoro_tts import KokoroError, KokoroSynthesizer, KokoroVoice
from scp_anons.models import VoiceModel
from scp_anons.rvc_client import RvcClient
from scp_anons.rvc_engine import BuiltinRvcEngine
from scp_anons.server import create_app
from scp_anons.tts import PiperSynthesizer

SAMPLE_CONFIG = json.dumps(
    {
        "num_symbols": 256,
        "language": {"code": "tr_TR"},
        "audio": {"sample_rate": 22050},
    }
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
    (audio_dir / "alarm_us_eas.wav").write_bytes(_make_wav_bytes())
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


class _StubKokoroSynthesizer(KokoroSynthesizer):
    """Deterministic test double for KokoroSynthesizer."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        super().__init__()
        self._fail_with = fail_with

    def synthesize_wav(self, voice: KokoroVoice, text: str) -> bytes:
        if self._fail_with is not None:
            raise self._fail_with
        return _make_wav_bytes()


class _StubEdgeSynthesizer(EdgeTTSSynthesizer):
    """Deterministic test double for EdgeTTSSynthesizer."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        super().__init__()
        self._fail_with = fail_with

    def synthesize_wav(
        self,
        voice: EdgeVoice,
        text: str,
        rate: str = "+0%",
        pitch: str = "+0Hz",
    ) -> bytes:
        if self._fail_with is not None:
            raise self._fail_with
        return _make_wav_bytes()


class _StubRvcClient(RvcClient):
    """Deterministic test double for RvcClient."""

    def convert_wav(
        self,
        wav_bytes: bytes,
        model_name: str,
        pitch_shift: int = 0,
        api_url: str | None = None,
    ) -> bytes:
        return wav_bytes


class _StubBuiltinRvcEngine(BuiltinRvcEngine):
    """Deterministic test double for BuiltinRvcEngine."""

    def convert_wav(
        self,
        wav_bytes: bytes,
        pth_path: Path,
        pitch_shift: int = 0,
    ) -> bytes:
        assert pth_path.is_file()
        return wav_bytes


def test_health_index_upload_list_and_synthesize(tmp_path: Path) -> None:
    """Full end-to-end API flow for Piper, Kokoro, Edge-TTS, and built-in RVC."""
    paths = _make_paths(tmp_path)
    app = create_app(
        paths=paths,
        synthesizer=_StubSynthesizer(),
        kokoro_synthesizer=_StubKokoroSynthesizer(),
        edge_synthesizer=_StubEdgeSynthesizer(),
        rvc_client=_StubRvcClient(),
        rvc_engine=_StubBuiltinRvcEngine(),
    )
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200
    initial_models = client.get("/api/models").json()
    assert initial_models["models"] == []
    assert initial_models["kokoro_voices"] == []
    assert len(initial_models["edge_voices"]) >= 2

    upload_resp = client.post(
        "/api/models/upload",
        files={
            "onnx_file": ("tr_TR-demo.onnx", b"ONNX_BYTES", "application/octet-stream"),
            "config_file": ("tr_TR-demo.onnx.json", SAMPLE_CONFIG, "application/json"),
        },
    )
    assert upload_resp.status_code == 201
    assert upload_resp.json()["model"]["id"] == "tr_TR-demo"

    kokoro_upload = client.post(
        "/api/kokoro/upload",
        files={"pt_file": ("am_santa.pt", b"PT_BYTES", "application/octet-stream")},
    )
    assert kokoro_upload.status_code == 201
    assert kokoro_upload.json()["voice"]["id"] == "am_santa"

    models_resp = client.get("/api/models").json()
    assert len(models_resp["models"]) == 1
    assert len(models_resp["kokoro_voices"]) == 1

    synth_resp = client.post(
        "/api/synthesize",
        json={
            "engine": "piper",
            "model_id": "tr_TR-demo",
            "text": "Dikkat, test anonsu.",
            "profile": "pa",
            "include_chime": True,
        },
    )
    assert synth_resp.status_code == 200
    assert synth_resp.headers["content-type"] == "audio/wav"
    assert synth_resp.content.startswith(b"RIFF")

    kokoro_synth = client.post(
        "/api/synthesize",
        json={
            "engine": "kokoro",
            "model_id": "am_santa",
            "text": "Attention all personnel.",
            "profile": "cassie",
            "alarm_type": "us_eas",
            "save_name": "omega1_alert",
        },
    )
    assert kokoro_synth.status_code == 200
    assert kokoro_synth.content.startswith(b"RIFF")

    no_alarm_synth = client.post(
        "/api/synthesize",
        json={
            "engine": "piper",
            "model_id": "tr_TR-demo",
            "text": "Sinyalsiz test.",
            "profile": "dry",
            "alarm_type": "none",
        },
    )
    assert no_alarm_synth.status_code == 200
    assert no_alarm_synth.content.startswith(b"RIFF")

    rvc_up = client.post(
        "/api/rvc/upload",
        files={"pth_file": ("cassie_v2.pth", b"FAKE_PTH", "application/octet-stream")},
    )
    assert rvc_up.status_code == 201
    rvc_list = client.get("/api/rvc/models")
    assert rvc_list.status_code == 200
    assert "cassie_v2" in rvc_list.json()["models"]

    edge_synth = client.post(
        "/api/synthesize",
        json={
            "engine": "edge",
            "model_id": "tr-TR-AhmetNeural",
            "text": "Dikkat, Alpha-1 tesise girdi.",
            "profile": "pa",
            "alarm_type": "chime",
            "use_rvc": True,
            "rvc_model": "cassie_v2",
            "rvc_pitch": -3,
        },
    )
    assert edge_synth.status_code == 200
    assert edge_synth.content.startswith(b"RIFF")

    # Lexicon CRUD
    lex_resp = client.get("/api/lexicon")
    assert lex_resp.status_code == 200
    assert lex_resp.json()["entries"]["SCP"] == "Es Si Pi"

    add_lex = client.post(
        "/api/lexicon",
        json={"term": "Warhead", "phonetic": "Vorhed"},
    )
    assert add_lex.status_code == 201
    assert add_lex.json()["entries"]["Warhead"] == "Vorhed"
    assert client.delete("/api/lexicon/Warhead").status_code == 204
    assert client.delete("/api/lexicon/Warhead").status_code == 404

    # Templates CRUD
    templates_resp = client.get("/api/templates")
    assert templates_resp.status_code == 200
    assert len(templates_resp.json()["templates"]) >= 1

    created_tpl = client.post(
        "/api/templates",
        json={
            "name": "Custom Unit Alert",
            "language": "tr",
            "pattern": "Dikkat {birim} {bolge} giriş yaptı.",
            "defaults": {"birim": "Omega-1", "bolge": "Sektör 4"},
        },
    )
    assert created_tpl.status_code == 201
    tpl_id = created_tpl.json()["template"]["id"]
    assert client.delete(f"/api/templates/{tpl_id}").status_code == 204
    assert client.delete("/api/templates/missing_id").status_code == 404

    # Library upload, list, download, delete
    lib_upload = client.post(
        "/api/library/upload",
        files={"wav_file": ("manual_clip.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert lib_upload.status_code == 201
    lib_items = client.get("/api/library").json()["items"]
    assert {item["id"] for item in lib_items} == {"omega1_alert", "manual_clip"}
    assert client.get("/api/library/manual_clip").status_code == 200
    assert client.delete("/api/library/manual_clip").status_code == 204
    assert client.get("/api/library/manual_clip").status_code == 404


def test_api_error_responses(tmp_path: Path) -> None:
    """API endpoints should return proper 400, 404, and 500 error codes."""
    paths = _make_paths(tmp_path)
    app = create_app(
        paths=paths,
        synthesizer=_StubSynthesizer(fail_with=RuntimeError("boom")),
        kokoro_synthesizer=_StubKokoroSynthesizer(fail_with=KokoroError("no kokoro")),
        edge_synthesizer=_StubEdgeSynthesizer(fail_with=EdgeTTSError("offline")),
    )
    client = TestClient(app)

    edge_err = client.post(
        "/api/synthesize",
        json={
            "engine": "edge",
            "model_id": "tr-TR-AhmetNeural",
            "text": "test",
            "profile": "pa",
        },
    )
    assert edge_err.status_code == 422

    bad_kokoro = client.post(
        "/api/kokoro/upload",
        files={"pt_file": ("bad.txt", b"x", "text/plain")},
    )
    assert bad_kokoro.status_code == 400

    client.post(
        "/api/kokoro/upload",
        files={"pt_file": ("am_santa.pt", b"PT", "application/octet-stream")},
    )
    kokoro_err = client.post(
        "/api/synthesize",
        json={
            "engine": "kokoro",
            "model_id": "am_santa",
            "text": "hi",
            "profile": "pa",
        },
    )
    assert kokoro_err.status_code == 422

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
        json={
            "engine": "piper",
            "model_id": "m",
            "text": "hi",
            "profile": "dry",
            "include_chime": False,
        },
    )
    assert err_resp.status_code == 500

    xtts_upload = client.post(
        "/api/xtts/upload",
        files={"wav_file": ("ref_speaker.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert xtts_upload.status_code == 201
    assert xtts_upload.json()["speaker"]["id"] == "ref_speaker"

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
