"""FastAPI web server for SCP Anons PA System V6 (Multi-Engine PA Studio)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from scp_anons import __version__
from scp_anons.audio_dsp import VALID_PROFILES, process_announcement
from scp_anons.cloud_tts import (
    CloudTTSError,
    ElevenLabsSynthesizer,
    GeminiTTSSynthesizer,
    list_elevenlabs_voices,
    list_gemini_voices,
)
from scp_anons.config import DEFAULT_MAX_UPLOAD_BYTES, AppPaths, get_default_paths
from scp_anons.converter import ConversionError, is_conversion_available
from scp_anons.edge_tts_engine import (
    EdgeTTSError,
    EdgeTTSSynthesizer,
    is_edge_tts_available,
    list_edge_voices,
    resolve_edge_voice,
)
from scp_anons.kokoro_tts import (
    KokoroError,
    KokoroSynthesizer,
    is_kokoro_available,
    list_kokoro_voices,
    resolve_kokoro_voice,
    save_kokoro_voice,
)
from scp_anons.library import (
    delete_saved_wav,
    list_saved_wavs,
    resolve_saved_wav,
    save_wav_to_library,
)
from scp_anons.models import (
    list_voice_models,
    resolve_voice_model,
    save_or_convert_uploaded_model,
)
from scp_anons.pronunciation import (
    apply_pronunciation_lexicon,
    delete_lexicon_entry,
    load_lexicon,
    save_lexicon_entry,
)
from scp_anons.rvc_client import (
    RvcClient,
    RvcError,
    is_rvc_configured,
    list_local_rvc_models,
    list_rvc_models,
    resolve_local_rvc_model,
    save_rvc_model,
)
from scp_anons.rvc_engine import BuiltinRvcEngine
from scp_anons.templates import delete_template, load_templates, save_template
from scp_anons.tts import PiperSynthesizer
from scp_anons.xtts_engine import (
    XttsError,
    XttsSynthesizer,
    is_xtts_available,
    list_xtts_speakers,
    resolve_xtts_speaker,
    save_xtts_speaker,
)

LOGGER = logging.getLogger(__name__)


class SynthesizeRequest(BaseModel):
    """Request payload for live multi-engine TTS synthesis."""

    engine: Literal["edge", "gemini", "elevenlabs", "piper", "kokoro", "xtts"] = Field(
        default="edge"
    )
    model_id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=1, max_length=2000)
    profile: str = Field(default="pa")
    include_chime: bool = Field(default=True)
    alarm_type: Literal["none", "chime", "us_eas", "emergency"] | None = Field(
        default=None
    )
    edge_rate: str = Field(default="-8%", max_length=12)
    edge_pitch: str = Field(default="-6Hz", max_length=12)
    speed: float = Field(default=1.0, ge=0.50, le=2.00)
    pitch_semitones: float = Field(default=0.0, ge=-12.0, le=12.0)
    apply_pronunciation: bool = Field(default=True)
    use_rvc: bool = Field(default=False)
    rvc_model: str | None = Field(default=None, max_length=128)
    rvc_pitch: int = Field(default=0, ge=-12, le=12)
    rvc_api_url: str | None = Field(default=None, max_length=256)
    api_key: str | None = Field(default=None, max_length=256)
    style_prompt: str | None = Field(default=None, max_length=500)
    xtts_language: str = Field(default="tr", max_length=16)
    save_name: str | None = Field(default=None, max_length=96)


class LexiconEntryRequest(BaseModel):
    """Request payload to add or update a phonetic pronunciation rule."""

    term: str = Field(..., min_length=1, max_length=80)
    phonetic: str = Field(..., min_length=1, max_length=120)


class TemplateRequest(BaseModel):
    """Request payload to create or update an announcement pattern template."""

    id: str | None = Field(default=None, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    language: str = Field(default="tr", max_length=16)
    pattern: str = Field(..., min_length=1, max_length=2000)
    defaults: dict[str, str] = Field(default_factory=dict)


def _mount_static_assets(app: FastAPI, project_root: Path) -> None:
    """Mount frontend static folders when present on disk."""
    src_dir = project_root / "src"
    assets_dir = project_root / "assets"
    if src_dir.is_dir():
        app.mount("/src", StaticFiles(directory=str(src_dir)), name="src")
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")


def create_app(
    paths: AppPaths | None = None,
    synthesizer: PiperSynthesizer | None = None,
    kokoro_synthesizer: KokoroSynthesizer | None = None,
    edge_synthesizer: EdgeTTSSynthesizer | None = None,
    gemini_synthesizer: GeminiTTSSynthesizer | None = None,
    elevenlabs_synthesizer: ElevenLabsSynthesizer | None = None,
    xtts_synthesizer: XttsSynthesizer | None = None,
    rvc_client: RvcClient | None = None,
    rvc_engine: BuiltinRvcEngine | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create and configure the SCP Anons FastAPI application."""
    resolved_paths = paths or get_default_paths()
    piper_engine = synthesizer or PiperSynthesizer()
    kokoro_engine = kokoro_synthesizer or KokoroSynthesizer()
    edge_engine = edge_synthesizer or EdgeTTSSynthesizer()
    gemini_engine = gemini_synthesizer or GeminiTTSSynthesizer()
    elevenlabs_engine = elevenlabs_synthesizer or ElevenLabsSynthesizer()
    xtts_engine = xtts_synthesizer or XttsSynthesizer()
    remote_rvc = rvc_client or RvcClient()
    builtin_rvc = rvc_engine or BuiltinRvcEngine()

    app = FastAPI(title="SCP Anons PA System V6", version=__version__)

    @app.middleware("http")
    async def disable_frontend_cache(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/src/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    @app.get("/api/health")
    def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "checkpoint_conversion": is_conversion_available(),
            "kokoro_available": is_kokoro_available(),
            "edge_tts_available": is_edge_tts_available(),
            "xtts_available": is_xtts_available(),
            "rvc_available": True,
            "rvc_configured": is_rvc_configured(),
        }

    @app.get("/api/rvc/models")
    def get_rvc_models(api_url: str | None = None) -> dict[str, Any]:
        try:
            remote_models = list_rvc_models(api_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        local_models = list_local_rvc_models(resolved_paths.resolved_rvc_dir())
        merged = sorted(set(local_models) | set(remote_models))
        return {
            "configured": is_rvc_configured(api_url),
            "models": merged,
        }

    @app.post("/api/rvc/upload", status_code=201)
    async def upload_rvc_model(
        pth_file: Annotated[UploadFile, File(...)],
        index_file: Annotated[UploadFile | None, File()] = None,
    ) -> dict[str, Any]:
        pth_bytes = await pth_file.read()
        index_bytes = await index_file.read() if index_file is not None else None
        index_name = index_file.filename if index_file is not None else None
        try:
            saved = save_rvc_model(
                rvc_dir=resolved_paths.resolved_rvc_dir(),
                pth_name=pth_file.filename or "",
                pth_bytes=pth_bytes,
                max_bytes=max_upload_bytes,
                index_name=index_name,
                index_bytes=index_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"model": saved}

    @app.get("/api/models")
    def get_models() -> dict[str, list[dict[str, Any]]]:
        piper_models = list_voice_models(resolved_paths.models_dir)
        kokoro_voices = list_kokoro_voices(resolved_paths.resolved_kokoro_dir())
        xtts_speakers = list_xtts_speakers(resolved_paths.resolved_xtts_dir())
        return {
            "models": [model.to_public_dict() for model in piper_models],
            "kokoro_voices": [voice.to_public_dict() for voice in kokoro_voices],
            "edge_voices": [voice.to_public_dict() for voice in list_edge_voices()],
            "gemini_voices": [voice.to_public_dict() for voice in list_gemini_voices()],
            "elevenlabs_voices": [
                voice.to_public_dict() for voice in list_elevenlabs_voices()
            ],
            "xtts_speakers": [speaker.to_public_dict() for speaker in xtts_speakers],
        }

    @app.post("/api/models/upload", status_code=201)
    async def upload_model(
        onnx_file: Annotated[UploadFile, File(...)],
        config_file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        model_bytes = await onnx_file.read()
        config_bytes = await config_file.read()
        try:
            saved, converted = save_or_convert_uploaded_model(
                models_dir=resolved_paths.models_dir,
                model_name=onnx_file.filename or "",
                model_bytes=model_bytes,
                config_name=config_file.filename or "",
                config_bytes=config_bytes,
                max_bytes=max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ConversionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"model": saved.to_public_dict(), "converted": converted}

    @app.post("/api/kokoro/upload", status_code=201)
    async def upload_kokoro_voice(
        pt_file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        data = await pt_file.read()
        try:
            saved = save_kokoro_voice(
                kokoro_dir=resolved_paths.resolved_kokoro_dir(),
                filename=pt_file.filename or "",
                data=data,
                max_bytes=max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"voice": saved.to_public_dict()}

    @app.post("/api/xtts/upload", status_code=201)
    async def upload_xtts_speaker(
        wav_file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        data = await wav_file.read()
        try:
            saved = save_xtts_speaker(
                xtts_dir=resolved_paths.resolved_xtts_dir(),
                filename=wav_file.filename or "",
                wav_bytes=data,
                max_bytes=max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"speaker": saved.to_public_dict()}

    @app.get("/api/lexicon")
    def get_lexicon() -> dict[str, dict[str, str]]:
        return {"entries": load_lexicon(resolved_paths.resolved_lexicon_path())}

    @app.post("/api/lexicon", status_code=201)
    def upsert_lexicon(request: LexiconEntryRequest) -> dict[str, dict[str, str]]:
        try:
            entries = save_lexicon_entry(
                resolved_paths.resolved_lexicon_path(),
                request.term,
                request.phonetic,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"entries": entries}

    @app.delete("/api/lexicon/{term}", status_code=204)
    def remove_lexicon(term: str) -> Response:
        try:
            delete_lexicon_entry(resolved_paths.resolved_lexicon_path(), term)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(status_code=204)

    @app.get("/api/templates")
    def get_templates() -> dict[str, list[dict[str, Any]]]:
        items = load_templates(resolved_paths.resolved_templates_path())
        return {"templates": [item.to_public_dict() for item in items]}

    @app.post("/api/templates", status_code=201)
    def upsert_template(request: TemplateRequest) -> dict[str, Any]:
        try:
            saved = save_template(
                templates_path=resolved_paths.resolved_templates_path(),
                template_id=request.id,
                name=request.name,
                language=request.language,
                pattern=request.pattern,
                defaults=request.defaults,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"template": saved.to_public_dict()}

    @app.delete("/api/templates/{template_id}", status_code=204)
    def remove_template(template_id: str) -> Response:
        try:
            delete_template(resolved_paths.resolved_templates_path(), template_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(status_code=204)

    @app.get("/api/library")
    def get_library() -> dict[str, list[dict[str, Any]]]:
        items = list_saved_wavs(resolved_paths.resolved_saved_dir())
        return {"items": [item.to_public_dict() for item in items]}

    @app.post("/api/library/upload", status_code=201)
    async def upload_library_wav(
        wav_file: Annotated[UploadFile, File(...)],
    ) -> dict[str, Any]:
        wav_bytes = await wav_file.read()
        try:
            saved = save_wav_to_library(
                saved_dir=resolved_paths.resolved_saved_dir(),
                name=wav_file.filename or "",
                wav_bytes=wav_bytes,
                max_bytes=max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"item": saved.to_public_dict()}

    @app.get("/api/library/{wav_id}")
    def download_library_wav(wav_id: str) -> FileResponse:
        try:
            wav_path = resolve_saved_wav(resolved_paths.resolved_saved_dir(), wav_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(wav_path, media_type="audio/wav", filename=wav_path.name)

    @app.delete("/api/library/{wav_id}", status_code=204)
    def remove_library_wav(wav_id: str) -> Response:
        try:
            delete_saved_wav(resolved_paths.resolved_saved_dir(), wav_id)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(status_code=204)

    @app.post("/api/synthesize")
    def synthesize_announcement(request: SynthesizeRequest) -> Response:
        if request.profile not in VALID_PROFILES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid profile '{request.profile}'.",
            )

        try:
            effective_text = request.text
            if request.apply_pronunciation:
                entries = load_lexicon(resolved_paths.resolved_lexicon_path())
                effective_text = apply_pronunciation_lexicon(effective_text, entries)

            raw_wav, model_label = _dispatch_synthesis(
                request=request,
                text=effective_text,
                paths=resolved_paths,
                piper_engine=piper_engine,
                kokoro_engine=kokoro_engine,
                edge_engine=edge_engine,
                gemini_engine=gemini_engine,
                elevenlabs_engine=elevenlabs_engine,
                xtts_engine=xtts_engine,
            )

            if request.use_rvc:
                if is_rvc_configured(request.rvc_api_url):
                    raw_wav = remote_rvc.convert_wav(
                        wav_bytes=raw_wav,
                        model_name=request.rvc_model or "",
                        pitch_shift=request.rvc_pitch,
                        api_url=request.rvc_api_url,
                    )
                else:
                    pth_path = resolve_local_rvc_model(
                        resolved_paths.resolved_rvc_dir(),
                        request.rvc_model or "",
                    )
                    raw_wav = builtin_rvc.convert_wav(
                        wav_bytes=raw_wav,
                        pth_path=pth_path,
                        pitch_shift=request.rvc_pitch,
                    )

            resolved_alarm = (
                request.alarm_type
                if request.alarm_type is not None
                else ("chime" if request.include_chime else "none")
            )
            chime_path = resolved_paths.resolved_alarm_path(resolved_alarm)
            processed_wav = process_announcement(
                speech_wav=raw_wav,
                profile=request.profile,
                chime_path=chime_path,
                speed=request.speed,
                pitch_semitones=request.pitch_semitones,
            )

            if request.save_name and request.save_name.strip():
                save_wav_to_library(
                    saved_dir=resolved_paths.resolved_saved_dir(),
                    name=request.save_name.strip(),
                    wav_bytes=processed_wav,
                    max_bytes=max_upload_bytes,
                )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (KokoroError, EdgeTTSError, CloudTTSError, XttsError, RvcError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            LOGGER.exception("TTS synthesis failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        filename = f"V6_{request.engine}_{model_label}_{request.profile}.wav"
        return Response(
            content=processed_wav,
            media_type="audio/wav",
            headers={"Content-Disposition": f'inline; filename="{filename}"'},
        )

    @app.get("/")
    def serve_index() -> FileResponse:
        index_path = resolved_paths.project_root / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="index.html not found")
        return FileResponse(index_path)

    _mount_static_assets(app, resolved_paths.project_root)
    return app


def _dispatch_synthesis(
    request: SynthesizeRequest,
    text: str,
    paths: AppPaths,
    piper_engine: PiperSynthesizer,
    kokoro_engine: KokoroSynthesizer,
    edge_engine: EdgeTTSSynthesizer,
    gemini_engine: GeminiTTSSynthesizer,
    elevenlabs_engine: ElevenLabsSynthesizer,
    xtts_engine: XttsSynthesizer,
) -> tuple[bytes, str]:
    """Route a synthesis request to the selected TTS backend."""
    if request.engine == "kokoro":
        voice = resolve_kokoro_voice(paths.resolved_kokoro_dir(), request.model_id)
        return kokoro_engine.synthesize_wav(voice, text), voice.id
    if request.engine == "edge":
        edge_voice = resolve_edge_voice(request.model_id)
        wav = edge_engine.synthesize_wav(
            edge_voice,
            text,
            rate=request.edge_rate,
            pitch=request.edge_pitch,
        )
        return wav, edge_voice.id
    if request.engine == "gemini":
        wav = gemini_engine.synthesize_wav(
            voice_name=request.model_id,
            text=text,
            api_key=request.api_key,
            style_prompt=request.style_prompt,
        )
        return wav, request.model_id
    if request.engine == "elevenlabs":
        wav = elevenlabs_engine.synthesize_wav(
            voice_id=request.model_id,
            text=text,
            api_key=request.api_key,
        )
        return wav, request.model_id
    if request.engine == "xtts":
        speaker = resolve_xtts_speaker(paths.resolved_xtts_dir(), request.model_id)
        wav = xtts_engine.synthesize_wav(
            speaker=speaker,
            text=text,
            language=request.xtts_language,
        )
        return wav, speaker.id

    model = resolve_voice_model(paths.models_dir, request.model_id)
    return piper_engine.synthesize_wav(model, text), model.id
