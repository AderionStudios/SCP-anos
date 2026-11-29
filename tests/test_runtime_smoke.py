"""Real runtime smoke tests (no mocks) to catch broken transitive dependencies."""

from __future__ import annotations

import importlib
from pathlib import Path

from fastapi.testclient import TestClient

from scp_anons.server import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_real_runtime_imports_and_versions() -> None:
    """All core TTS engines and compatible transformers must import cleanly."""
    for module_name in (
        "edge_tts",
        "httpx",
        "soundfile",
        "torch",
        "torchaudio",
        "piper.voice",
        "kokoro",
        "TTS.api",
        "transformers",
    ):
        importlib.import_module(module_name)

    transformers = importlib.import_module("transformers")
    major = int(str(transformers.__version__).split(".", maxsplit=1)[0])
    assert major == 4, (
        f"coqui-tts requires transformers 4.x, found {transformers.__version__}"
    )


def test_real_torchaudio_load_intro_chime() -> None:
    """torchaudio.load must work on CPU without missing CUDA shared libraries."""
    torchaudio = importlib.import_module("torchaudio")
    chime_path = PROJECT_ROOT / "assets" / "audio" / "intro_chime.wav"
    waveform, sample_rate = torchaudio.load(str(chime_path))
    assert sample_rate == 22050
    assert waveform.shape[0] == 2
    assert waveform.shape[1] > 0


def test_real_app_bootstrap_and_health() -> None:
    """Real FastAPI app must boot and report all installed TTS engines."""
    app = create_app()
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["edge_tts_available"] is True
    assert payload["kokoro_available"] is True
    assert payload["xtts_available"] is True
    assert payload["checkpoint_conversion"] is True

    assert client.get("/").status_code == 200
    assert client.get("/api/templates").status_code == 200
    assert client.get("/api/models").status_code == 200
    assert client.get("/api/library").status_code == 200
