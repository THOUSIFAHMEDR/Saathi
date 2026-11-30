"""Configuration settings for the SAATHI backend."""

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_git_commit() -> str:
    try:
        git_dir = Path(__file__).resolve().parent.parent.parent / ".git"
        head_file = git_dir / "HEAD"
        if head_file.exists():
            ref = head_file.read_text().strip()
            if ref.startswith("ref:"):
                ref_path = git_dir / ref.split("ref:", 1)[1].strip()
                if ref_path.exists():
                    return ref_path.read_text().strip()[:7]
            return ref[:7]
    except Exception:
        pass
    return "f9fb740"


_START_TIME = datetime.now(timezone.utc).isoformat()
_COMMIT = _resolve_git_commit()


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(env_prefix="SAATHI_", extra="ignore")

    app_name: str = "SAATHI MVP API"
    app_version: str = "0.2.0"
    git_commit: str = _COMMIT
    build_id: str = f"v0.2.0-{_COMMIT}"
    server_started_at: str = _START_TIME

    # CPU inference is the default so SAATHI runs reliably on ordinary computers.
    # Set SAATHI_DEVICE=auto or SAATHI_DEVICE=cuda only if GPU compatibility is verified.
    device: str = "cpu"

    # Primary closed-set detector: yolo26s-objv1-150 (Objects365, 365 classes).
    # OpenVINO FP32 model directory for Intel iGPU (xpu); falls back to PyTorch .pt on CPU.
    yolo_model: str = "yolo26s-objv1-150_openvino_model"
    # Legacy fallback if OpenVINO directory is unavailable
    yolo_model_pt_fallback: str = "yolo26s-objv1-150.pt"
    yolo_imgsz: int = 640
    # Preferred OpenVINO inference device. Defaults to "cpu" for broad compatibility.
    yolo_device: str = "cpu"

    # Secondary open-vocabulary detector: YOLOE-26n (selective use only)
    yolo_open_vocab_model: str = "yoloe-26n-seg.pt"
    # Pre-encoded YOLOE text-embedding cache (created once at startup, avoids MobileCLIP at runtime)
    yolo_open_vocab_pe_cache: str = "yoloe_preset_pe.pt"
    yolo_open_vocab_fallback_enabled: bool = True

    whisper_model: str = "base"
    whisper_compute_type: str = "int8"
    whisper_cpu_threads: int = 4
    whisper_beam_size: int = 1
    semantic_model_repo: str = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
    preload_models_on_startup: bool = True

    model_cache_dir: Path = Path(__file__).resolve().parent.parent / ".model_cache"

    # Detection & comparison thresholds
    detection_raw_conf: float = 0.25
    detection_report_conf: float = 0.40
    detection_high_conf: float = 0.55
    scene_similarity_warning_threshold: float = 0.42
    brightness_shift_warning_threshold: float = 48.0

    # Optional advanced reasoning provider (disabled by default; local mode needs no API key)
    adv_reasoning_enabled: bool = False
    allow_remote_reasoning: bool = False
    adv_reasoning_url: str = ""
    adv_reasoning_model: str = ""
    adv_reasoning_api_key: str = ""
    adv_reasoning_timeout_sec: float = 8.0

    # Upload limits
    max_image_bytes: int = 10 * 1024 * 1024
    max_audio_bytes: int = 15 * 1024 * 1024

    # CORS origins for local Vite frontend and Docker containers
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            clean = v.strip()
            if clean.startswith("[") and clean.endswith("]"):
                import json
                try:
                    parsed = json.loads(clean)
                    if isinstance(parsed, list):
                        return [str(item).strip() for item in parsed if item]
                except Exception:
                    pass
            return [origin.strip() for origin in clean.split(",") if origin.strip()]
        if isinstance(v, list):
            return [str(item).strip() for item in v if item]
        return [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]

    @property
    def adv_reasoning_status(self) -> str:
        """Evaluate status of optional advanced reasoning provider without throwing."""
        if not self.adv_reasoning_enabled:
            return "disabled"
        if not self.adv_reasoning_url or not self.adv_reasoning_model:
            return "not_configured"
        url = self.adv_reasoning_url.strip()
        is_local = url.startswith("http://127.0.0.1") or url.startswith("http://localhost")
        if not is_local and not self.adv_reasoning_api_key:
            return "key_not_set"
        return "ready"


settings = Settings()
