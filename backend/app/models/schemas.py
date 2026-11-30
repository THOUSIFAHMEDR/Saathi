"""Structured Pydantic models for observations, comparisons, speech, NLU, Q&A, and capabilities."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float


class DetectedObject(BaseModel):
    """A single object detection returned by YOLO26s / YOLOE-26n."""

    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    center_normalized: tuple[float, float] = (0.5, 0.5)
    area_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class SceneVisualSignature(BaseModel):
    """Lightweight in-memory visual summary for detecting major camera angle shifts."""

    grid_luma: list[float]
    color_hist: list[float]
    edge_density: float
    mean_brightness: float


class ObservationResult(BaseModel):
    """Structured result for a single real camera observation."""

    observation_index: Literal[1, 2]
    session_id: str
    captured_at: datetime
    image_width: int
    image_height: int
    mean_brightness: float
    is_low_light: bool = False
    is_blurry: bool = False
    blur_score: float = 0.0
    detections: list[DetectedObject] = Field(default_factory=list)
    uncertain_detections: list[DetectedObject] = Field(default_factory=list)
    class_counts: dict[str, int] = Field(default_factory=dict)
    total_reliable_objects: int = 0
    spoken_summary: str = ""
    language: str = "en"
    timing_ms: dict[str, float] = Field(default_factory=dict)
    visual_signature: SceneVisualSignature | None = Field(default=None, exclude=True)


class ObjectChange(BaseModel):
    """A single object-class difference between observation 1 and observation 2."""

    class_name: str
    change_type: Literal["appeared", "disappeared", "increased", "decreased", "unchanged"]
    count_before: int = 0
    count_after: int = 0
    delta: int = 0
    avg_confidence_before: float = 0.0
    avg_confidence_after: float = 0.0


class ComparisonResult(BaseModel):
    """Evidence-based comparison between two observations."""

    session_id: str
    compared_at: datetime
    reliability: Literal["high", "moderate", "low", "uncertain"]
    camera_shifted: bool = False
    scene_similarity_score: float = Field(default=1.0, ge=0.0, le=1.0)
    angle_warning: str | None = None
    uncertainty_reasons: list[str] = Field(default_factory=list)
    changes: list[ObjectChange] = Field(default_factory=list)
    unchanged_classes: list[ObjectChange] = Field(default_factory=list)
    uncertain_classes: list[str] = Field(default_factory=list)
    has_meaningful_change: bool = False
    spoken_summary: str = ""
    language: str = "en"


class SpeechRecognitionCapability(BaseModel):
    """Capability details for speech-to-text in a language."""

    supported: bool
    tier: Literal["demonstrable", "experimental", "unsupported"]
    whisper_code: str | None = None
    notes: str


class SpeechOutputCapability(BaseModel):
    """Capability details for browser-side text-to-speech."""

    bcp47_tags: list[str]
    requires_device_voice: bool = True
    templates_available: bool = False
    notes: str


class OfflineCapability(BaseModel):
    """Offline readiness breakdown for a language."""

    stt_offline_after_download: bool
    templates_available: bool
    tts_depends_on_device_voices: bool = True


class LanguageEntry(BaseModel):
    """Registry entry for an Indian Eighth Schedule or primary language."""

    code: str
    name: str
    native_name: str
    eighth_schedule: bool
    demonstrable: bool = False
    speech_recognition: SpeechRecognitionCapability
    speech_output: SpeechOutputCapability
    offline_available: OfflineCapability


CommandIntent = Literal[
    "start_awareness",
    "capture_first",
    "capture_second",
    "check_again",
    "compare",
    "pause",
    "resume",
    "stop",
    "stop_listening",
    "stop_everything",
    "switch_language",
    "repeat",
    "clarify",
    "speak_slowly",
    "speak_normal",
    "high_contrast",
    "normal_contrast",
    "help",
    "follow_up",
    "unknown",
]


class IntentAnalysis(BaseModel):
    """Structured result of multilingual semantic NLU."""

    command_intent: CommandIntent
    semantic_intent: str
    confidence: float = Field(ge=0.0, le=1.0)
    target_class: str | None = None
    used_coreference: bool = False
    needs_fresh_observation: bool = False
    modifier: Literal[
        "none",
        "still_there",
        "disappeared",
        "more_or_fewer",
        "position",
        "place_summary",
        "previous_observation",
        "clarify",
        "out_of_scope",
        "spatial_left",
        "spatial_right",
        "anything_else",
        "check_changes",
        "describe_surroundings",
    ] = "none"
    target_language: str | None = None
    method: Literal["semantic_onnx", "lexical_fallback", "rule_fast_path"] = "rule_fast_path"


class TranscriptionResult(BaseModel):
    """Result returned by /api/transcribe."""

    session_id: str
    text: str
    detected_language: str
    detected_language_name: str
    language_confidence: float = Field(ge=0.0, le=1.0)
    duration_seconds: float = Field(ge=0.0)
    recognized_command: CommandIntent = "unknown"
    semantic_analysis: IntentAnalysis | None = None
    target_language: str | None = None
    active_language: str
    language_supported_for_speech_templates: bool = True
    notice: str | None = None
    timing_ms: dict[str, float] = Field(default_factory=dict)

    # Diagnostic telemetry
    whisper_language: str = "en"
    whisper_confidence: float = 0.0
    transcript_language: str = "en"
    retry_attempted: bool = False
    retry_target_language: str | None = None
    retry_transcript: str | None = None
    retry_accepted: bool = False
    language_selection_reason: str = "whisper_default"
    session_language_before: str = "en"
    session_language_after: str = "en"
    response_language: str = "en"
    build_id: str = ""


class AskRequest(BaseModel):
    """Request payload for /api/ask."""

    question: str = Field(min_length=1, max_length=500)
    session_id: str = "default"
    language: str | None = None


class DebugTextIntentRequest(BaseModel):
    """Developer-only request payload to test NLU + action dispatch without microphone audio."""

    text: str = Field(min_length=1, max_length=500)
    session_id: str = "default"
    language: str | None = None


class AskResponse(BaseModel):
    """Grounded follow-up answer generated from current session data."""

    session_id: str
    question: str
    answer: str
    language: str
    grounded: bool = True
    answered_from_data: bool = True
    referenced_observation: Literal["none", "obs1", "obs2", "comparison"] = "none"
    referenced_class: str | None = None
    reasoning_path: Literal["fast_structured", "advanced_provider", "limitation_notice"] = "fast_structured"
    needs_fresh_observation: bool = False
    answer_en: str | None = None
    observation_age_seconds: float | None = None
    timing_ms: dict[str, float] = Field(default_factory=dict)


class SessionActionRequest(BaseModel):
    """Request payload for session lifecycle or language update."""

    session_id: str = "default"
    language: str | None = None


class SessionStateResponse(BaseModel):
    """Current in-memory state of an awareness session."""

    session_id: str
    status: Literal["idle", "active", "paused"]
    active_language: str
    preferred_language: str | None = None
    has_observation_1: bool = False
    has_observation_2: bool = False
    has_comparison: bool = False
    last_referenced_class: str | None = None
    turn_count: int = 0
    observation_1: ObservationResult | None = None
    observation_2: ObservationResult | None = None
    comparison: ComparisonResult | None = None
    message: str = ""


class ModelRuntimeInfo(BaseModel):
    """Status of loaded local AI models and compute device."""

    vision_model: str
    vision_loaded: bool
    vision_error: str | None = None
    speech_model: str
    speech_loaded: bool
    speech_error: str | None = None
    nlu_model: str = "paraphrase-multilingual-MiniLM-L12-v2-int8"
    nlu_loaded: bool = False
    nlu_error: str | None = None
    configured_device: str
    active_device: str
    cuda_available: bool
    cuda_device_name: str | None = None
    adv_reasoning_status: str = "disabled"


class HealthResponse(BaseModel):
    """Backend health and model status."""

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    git_commit: str = "unknown"
    build_id: str = "unknown"
    server_started_at: str = ""
    models: ModelRuntimeInfo
    privacy_mode: str = "in-memory-session-only"


class CapabilitiesResponse(BaseModel):
    """Full system capabilities and 22-language registry."""

    demonstrable_languages: list[str]
    eighth_schedule_count: int
    languages: list[LanguageEntry]
    offline_features: list[str]
    online_or_device_dependent_features: list[str]
    privacy_guarantees: list[str]
    models: ModelRuntimeInfo
