"""FastAPI application entry point for SAATHI MVP."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.languages import (
    DEMONSTRABLE_LANGUAGES,
    LANGUAGE_REGISTRY,
    classify_utterance_language,
    detect_script_language,
    normalize_language_code,
)
from app.models.schemas import (
    AskRequest,
    AskResponse,
    CapabilitiesResponse,
    ComparisonResult,
    DebugTextIntentRequest,
    HealthResponse,
    ModelRuntimeInfo,
    ObservationResult,
    SessionActionRequest,
    SessionStateResponse,
    TranscriptionResult,
)
from app.services.comparison import compare_observations
from app.services.nlu import nlu_service
from app.services.qa import answer_question
from app.services.session_store import session_store
from app.services.speech import SpeechAudioError, speech_service
from app.services.tts import TTS_EVALUATION_MATRIX, tts_service
from app.services.vision import vision_service


def _get_model_runtime_info() -> ModelRuntimeInfo:
    return ModelRuntimeInfo(
        vision_model=vision_service.model_name if vision_service.is_loaded else settings.yolo_model,
        vision_loaded=vision_service.is_loaded,
        vision_error=vision_service.load_error,
        speech_model=f"faster-whisper-{settings.whisper_model}",
        speech_loaded=speech_service.is_loaded,
        speech_error=speech_service.load_error,
        nlu_model="paraphrase-multilingual-MiniLM-L12-v2-int8",
        nlu_loaded=nlu_service.is_loaded,
        nlu_error=nlu_service.load_error,
        configured_device=settings.device,
        active_device=vision_service.device,
        cuda_available=vision_service.cuda_available,
        cuda_device_name=vision_service.cuda_name,
        adv_reasoning_status=settings.adv_reasoning_status,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload cached AI models on startup in background so FastAPI binds and responds immediately."""
    settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
    if settings.preload_models_on_startup:
        import logging
        import threading

        def _bg_preload():
            logger = logging.getLogger("saathi.startup")
            logger.info("Non-blocking background AI model preloader started.")
            for loader in (vision_service.load_model, speech_service.load_model, nlu_service.load_model):
                try:
                    loader()
                except Exception as e:
                    logger.warning("Background model loader warning: %s", e)
            try:
                vision_service.load_open_vocab_model()
            except Exception as e:
                logger.warning("Background open-vocab loader warning: %s", e)
            logger.info("Non-blocking background AI model preloader completed.")

        threading.Thread(target=_bg_preload, daemon=True, name="saathi-model-preloader").start()
    yield
    session_store.stop_and_clear("default")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Voice-first, multilingual AI accessibility companion MVP using YOLO26s, YOLOE-26n, and Faster-Whisper.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Return backend health and local model runtime status."""
    models = _get_model_runtime_info()
    status: Literal["ok", "degraded"] = (
        "degraded" if (models.vision_error or models.speech_error) else "ok"
    )
    return HealthResponse(
        status=status,
        app_name=settings.app_name,
        version=settings.app_version,
        git_commit=settings.git_commit,
        build_id=settings.build_id,
        server_started_at=settings.server_started_at,
        models=models,
    )


@app.get("/api/capabilities", response_model=CapabilitiesResponse)
async def get_capabilities() -> CapabilitiesResponse:
    """Return model status, 22 Eighth Schedule language capability registry, and offline/privacy info."""
    entries = list(LANGUAGE_REGISTRY.values())
    eighth_count = sum(1 for entry in entries if entry.eighth_schedule)
    return CapabilitiesResponse(
        demonstrable_languages=list(DEMONSTRABLE_LANGUAGES),
        eighth_schedule_count=eighth_count,
        languages=entries,
        offline_features=[
            "YOLO11n object detection (after initial weights download)",
            "Faster-Whisper multilingual speech recognition (after initial model download)",
            "Object count comparison and grounded follow-up Q&A",
            "Localized response templates for English, Hindi, and Kannada",
        ],
        online_or_device_dependent_features=[
            "First-run model weight downloads require internet connectivity",
            "Spoken output uses browser Web Speech API voices installed on the user's OS/browser",
        ],
        privacy_guarantees=[
            "Camera images and audio clips are processed in memory or deleted immediately after inference",
            "No raw camera images or audio recordings are permanently saved",
            "Observation and comparison records exist only in memory for the active session",
            "Stopping awareness immediately clears session observations and comparison results",
        ],
        models=_get_model_runtime_info(),
    )


@app.get("/api/tts/evaluation")
async def get_tts_evaluation() -> dict:
    """Return comprehensive evaluation matrix for Meta MMS-TTS, eSpeak-NG, Piper, and SAPI."""
    return {
        "engines": TTS_EVALUATION_MATRIX,
        "local_espeak_available": tts_service.has_local_espeak,
        "kannada_guideline": "Never pronounce Kannada Unicode through an English acoustic voice model.",
    }


@app.post("/api/session/start", response_model=SessionStateResponse)
async def start_session(payload: SessionActionRequest) -> SessionStateResponse:
    """Start a new awareness session."""
    session = session_store.start_session(payload.session_id, payload.language)
    return session_store.to_response(session, message="Awareness session started.")


@app.post("/api/session/pause", response_model=SessionStateResponse)
async def pause_session(payload: SessionActionRequest) -> SessionStateResponse:
    """Pause the current awareness session."""
    session = session_store.pause_session(payload.session_id)
    return session_store.to_response(session, message="Awareness session paused.")


@app.post("/api/session/resume", response_model=SessionStateResponse)
async def resume_session(payload: SessionActionRequest) -> SessionStateResponse:
    """Resume the current awareness session."""
    session = session_store.resume_session(payload.session_id)
    return session_store.to_response(session, message="Awareness session resumed.")


@app.post("/api/session/stop", response_model=SessionStateResponse)
async def stop_session(
    payload: SessionActionRequest | None = Body(default=None),
) -> SessionStateResponse:
    """Stop awareness and idempotently clear all session observations and comparison data."""
    sid = (payload.session_id if payload and payload.session_id.strip() else "default").strip()
    session = session_store.stop_and_clear(sid)
    return session_store.to_response(session, message="Awareness stopped and session data cleared.")


@app.post("/api/session/language", response_model=SessionStateResponse)
async def update_session_language(payload: SessionActionRequest) -> SessionStateResponse:
    """Set explicit preferred language for the session."""
    if not payload.language:
        raise HTTPException(status_code=422, detail="Language code is required.")
    session = session_store.set_language(
        payload.session_id,
        payload.language,
        is_explicit_preference=True,
    )
    return session_store.to_response(
        session,
        message=f"Active language set to {session.active_language}.",
    )


@app.get("/api/session/{session_id}", response_model=SessionStateResponse)
async def get_session(session_id: str = "default") -> SessionStateResponse:
    """Fetch current in-memory session state."""
    session = session_store.get_or_create(session_id)
    return session_store.to_response(session)


@app.post("/api/transcribe", response_model=TranscriptionResult)
async def transcribe_speech(
    audio: UploadFile = File(...),
    session_id: str = Form("default"),
) -> TranscriptionResult:
    """Transcribe real recorded speech with per-utterance language detection and semantic NLU."""
    session = session_store.get_or_create(session_id)
    has_obs = session.observation_1 is not None or session.observation_2 is not None
    try:
        audio_bytes = await audio.read()
        result = speech_service.transcribe_audio_bytes(
            audio_bytes=audio_bytes,
            filename=audio.filename,
            content_type=audio.content_type,
            session_id=session_id,
            current_active_language=session.active_language,
            preferred_language=session.preferred_language,
            session_active=(session.status == "active"),
            has_observation=has_obs,
            last_referenced_class=session.last_referenced_class,
        )
    except SpeechAudioError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Speech transcription failed: {exc}",
        ) from exc

    session_store.set_language(
        session_id,
        result.active_language,
        is_explicit_preference=(result.recognized_command == "switch_language"),
    )
    target_cls = result.semantic_analysis.target_class if result.semantic_analysis else None
    session_store.record_turn(
        session_id=session_id,
        role="user",
        text=result.text,
        language=result.active_language,
        intent=result.recognized_command,
        referenced_class=target_cls,
    )
    return result


@app.post("/api/observations", response_model=ObservationResult)
async def create_observation(
    image: UploadFile = File(...),
    observation_index: int = Form(...),
    session_id: str = Form("default"),
    language: str | None = Form(None),
    promote_previous: bool = Form(False),
    open_vocab_classes: str | None = Form(None),
) -> ObservationResult:
    """Process a live camera frame through YOLO26s (+ selective YOLOE-26n) without saving the image to disk."""
    if observation_index not in (1, 2):
        raise HTTPException(
            status_code=422,
            detail="observation_index must be 1 or 2.",
        )

    session = session_store.get_or_create(session_id)
    if session.status == "paused":
        raise HTTPException(
            status_code=409,
            detail="Awareness session is paused. Resume the session before capturing observations.",
        )

    ov_classes = (
        [c.strip() for c in open_vocab_classes.split(",") if c.strip()]
        if open_vocab_classes
        else None
    )
    lang = normalize_language_code(language or session.active_language)
    try:
        image_bytes = await image.read()
        obs = vision_service.analyze_image_bytes(
            image_bytes=image_bytes,
            observation_index=observation_index,
            session_id=session_id,
            language=lang,
            open_vocab_classes=ov_classes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Vision analysis failed: {exc}",
        ) from exc

    session_store.set_observation(session_id, obs, promote_previous=promote_previous)
    return obs


@app.post("/api/compare", response_model=ComparisonResult)
async def compare_session_observations(payload: SessionActionRequest) -> ComparisonResult:
    """Compare observation 1 and observation 2 in the active session."""
    session = session_store.get_or_create(payload.session_id)
    if session.observation_1 is None or session.observation_2 is None:
        raise HTTPException(
            status_code=400,
            detail="Both observation 1 and observation 2 must be captured before comparing.",
        )

    lang = normalize_language_code(payload.language or session.active_language)
    comparison = compare_observations(
        obs1=session.observation_1,
        obs2=session.observation_2,
        language=lang,
    )
    session_store.set_comparison(payload.session_id, comparison)
    return comparison


@app.post("/api/ask", response_model=AskResponse)
async def ask_follow_up(payload: AskRequest) -> AskResponse:
    """Answer a follow-up question strictly from current session observations and conversational context."""
    session = session_store.get_or_create(payload.session_id)
    analysis = nlu_service.analyze(
        payload.question,
        session_active=(session.status == "active"),
        has_observation=(session.observation_1 is not None or session.observation_2 is not None),
        last_referenced_class=session.last_referenced_class,
    )
    resp = answer_question(
        session=session,
        question=payload.question,
        language_override=payload.language,
        analysis=analysis,
    )
    session_store.record_turn(
        session_id=payload.session_id,
        role="assistant",
        text=resp.answer,
        language=resp.language,
        intent=analysis.semantic_intent,
        referenced_class=resp.referenced_class,
    )
    return resp


@app.post("/api/debug/text-intent", response_model=TranscriptionResult)
async def debug_evaluate_text_intent(payload: DebugTextIntentRequest) -> TranscriptionResult:
    """Developer-only endpoint passing direct text through the same NLU + command pipeline as speech."""
    import time

    t0 = time.perf_counter()
    session = session_store.get_or_create(payload.session_id)
    has_obs = session.observation_1 is not None or session.observation_2 is not None

    cls_res = classify_utterance_language(
        transcript=payload.text,
        whisper_lang="en",
        whisper_prob=1.0,
        current_session_lang=session.active_language,
        preferred_lang=payload.language or session.preferred_language,
    )
    lang = cls_res.detected_language

    analysis = nlu_service.analyze(
        payload.text,
        session_active=(session.status == "active"),
        has_observation=has_obs,
        last_referenced_class=session.last_referenced_class,
    )
    nlu_ms = round((time.perf_counter() - t0) * 1000, 2)

    next_lang = analysis.target_language if (analysis.command_intent == "switch_language" and analysis.target_language) else cls_res.response_language
    session_store.set_language(
        payload.session_id,
        next_lang,
        is_explicit_preference=(analysis.command_intent == "switch_language"),
    )
    session_store.record_turn(
        session_id=payload.session_id,
        role="user",
        text=payload.text,
        language=next_lang,
        intent=analysis.command_intent,
        referenced_class=analysis.target_class,
    )
    entry = LANGUAGE_REGISTRY.get(lang)
    return TranscriptionResult(
        session_id=payload.session_id,
        text=payload.text,
        detected_language=lang,
        detected_language_name=entry.name if entry else lang,
        language_confidence=cls_res.confidence,
        duration_seconds=0.0,
        recognized_command=analysis.command_intent,
        semantic_analysis=analysis,
        target_language=analysis.target_language,
        active_language=next_lang,
        language_supported_for_speech_templates=(next_lang in DEMONSTRABLE_LANGUAGES),
        timing_ms={"decode_ms": 0.0, "stt_ms": 0.0, "nlu_ms": nlu_ms, "total_ms": nlu_ms},
        whisper_language="debug_text",
        whisper_confidence=1.0,
        transcript_language=cls_res.transcript_language,
        retry_attempted=False,
        retry_target_language=None,
        retry_transcript=None,
        retry_accepted=False,
        language_selection_reason=cls_res.reason,
        session_language_before=session.active_language,
        session_language_after=next_lang,
        response_language=next_lang,
        build_id=settings.build_id,
    )
