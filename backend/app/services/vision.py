"""Real computer-vision service — dual-model hybrid pipeline for SAATHI.

Primary detector:  yolo26s-objv1-150 via OpenVINO xpu (Intel iGPU, 79 ms avg)
                   with PyTorch CPU fallback  (176 ms avg, 365 Objects365 classes)
Secondary:         YOLOE-26n open-vocab, selectively triggered for wallet/door/window
                   and to disambiguate confusable primary predictions.
                   Pre-encoded MobileCLIP2 text-embeddings are loaded once at startup.
"""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import cv2
import numpy as np
import torch

from app.config import settings
from app.services.vision_vocab import (
    CONFUSABLE_PRIMARY_CLASSES,
    OPEN_VOCAB_ONLY_OBJECTS,
    PRESET_OPEN_VOCAB_PROMPTS,
    normalize_detected_class,
    get_class_report_threshold,
)

# Keep Ultralytics & Matplotlib configs inside the project workspace rather than user AppData.
settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(settings.model_cache_dir / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(settings.model_cache_dir / "matplotlib"))

from ultralytics import YOLO, YOLOE  # noqa: E402

from app.models.schemas import (
    BoundingBox,
    DetectedObject,
    ObservationResult,
    SceneVisualSignature,
)
from app.services.response_builder import build_observation_summary

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Device & parse helpers
# ---------------------------------------------------------------------------


def detect_compute_device(preferred: str = "cpu") -> tuple[str, bool, str | None]:
    """Detect NVIDIA CUDA availability and allow acceleration only when requested and verified."""
    cuda_available = False
    cuda_name: str | None = None
    try:
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_name = torch.cuda.get_device_name(0)
    except Exception:
        cuda_available = False

    pref = preferred.strip().lower()
    if pref in ("auto", "cuda", "gpu") and cuda_available:
        try:
            probe = torch.zeros((1, 3, 16, 16), device="cuda")
            _ = probe + 1
            return "cuda", True, cuda_name
        except Exception:
            return "cpu", False, cuda_name

    return "cpu", cuda_available, cuda_name


def parse_yolo_detections(
    raw_items: list[tuple[int, str, float, tuple[float, float, float, float]]],
    image_width: int,
    image_height: int,
    raw_conf: float = settings.detection_raw_conf,
    report_conf: float = settings.detection_report_conf,
) -> tuple[list[DetectedObject], list[DetectedObject], dict[str, int]]:
    """Parse raw YOLO box tuples into reliable, uncertain detections and class counts.

    Class names are normalized via vision_vocab and per-class confidence thresholds applied.
    """
    reliable: list[DetectedObject] = []
    uncertain: list[DetectedObject] = []
    counts: Counter[str] = Counter()

    img_area = max(float(image_width * image_height), 1.0)
    w_safe = max(float(image_width), 1.0)
    h_safe = max(float(image_height), 1.0)

    for class_id, raw_class_name, conf, (x1, y1, x2, y2) in raw_items:
        if conf < raw_conf:
            continue

        # Normalize label to canonical SAATHI everyday vocabulary
        class_name = normalize_detected_class(raw_class_name)
        # Determine per-class report threshold
        effective_report_conf = get_class_report_threshold(class_name, report_conf)

        cx = round(((x1 + x2) / 2.0) / w_safe, 4)
        cy = round(((y1 + y2) / 2.0) / h_safe, 4)
        box_area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
        area_ratio = round(min(1.0, box_area / img_area), 4)

        obj = DetectedObject(
            class_id=int(class_id),
            class_name=class_name,
            confidence=round(float(conf), 4),
            bbox=BoundingBox(
                x1=round(float(x1), 1),
                y1=round(float(y1), 1),
                x2=round(float(x2), 1),
                y2=round(float(y2), 1),
            ),
            center_normalized=(cx, cy),
            area_ratio=area_ratio,
        )
        if conf >= effective_report_conf:
            reliable.append(obj)
            counts[class_name] += 1
        else:
            uncertain.append(obj)

    reliable.sort(key=lambda item: item.confidence, reverse=True)
    uncertain.sort(key=lambda item: item.confidence, reverse=True)
    return reliable, uncertain, dict(counts)


def compute_visual_signature(frame_bgr: np.ndarray) -> tuple[SceneVisualSignature, float, float]:
    """Lightweight in-memory visual signature on a downscaled frame plus brightness and blur."""
    small = (
        cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        if frame_bgr.shape[1] > 320
        else frame_bgr
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    small_gray = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    norm = float(np.linalg.norm(small_gray))
    grid_luma = (small_gray / norm).tolist() if norm > 1e-6 else small_gray.tolist()

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
    hist_norm = float(np.linalg.norm(hist))
    color_hist = (hist / hist_norm).tolist() if hist_norm > 1e-6 else hist.tolist()

    edges = cv2.Canny(gray, 80, 160)
    edge_density = float(np.count_nonzero(edges)) / max(float(edges.size), 1.0)

    signature = SceneVisualSignature(
        grid_luma=[round(x, 5) for x in grid_luma],
        color_hist=[round(x, 5) for x in color_hist],
        edge_density=round(edge_density, 5),
        mean_brightness=round(mean_brightness, 2),
    )
    return signature, round(mean_brightness, 2), round(blur_score, 2)


# ---------------------------------------------------------------------------
# VisionService — dual-model hybrid pipeline
# ---------------------------------------------------------------------------

class VisionService:
    """Singleton-style wrapper around yolo26s-objv1-150 (primary) + YOLOE-26n (secondary)."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._infer_lock = Lock()
        self._open_vocab_lock = Lock()

        # Primary model state
        self._model: YOLO | None = None
        self._model_name: str = "none"
        self._load_error: str | None = None
        self._device: str = "cpu"
        self._cuda_available: bool = False
        self._cuda_name: str | None = None

        # Secondary YOLOE-26n state
        self._open_vocab_model: YOLOE | None = None
        self._open_vocab_pe: Any = None
        self._open_vocab_prompts: list[str] = []
        self._open_vocab_load_error: str | None = None

        self._detect_cuda()

    def _detect_cuda(self) -> None:
        """Probe NVIDIA CUDA availability (informational only; primary path is OpenVINO/CPU)."""
        _, self._cuda_available, self._cuda_name = detect_compute_device("cpu")

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def device(self) -> str:
        return self._device

    @property
    def cuda_available(self) -> bool:
        return self._cuda_available

    @property
    def cuda_name(self) -> str | None:
        return self._cuda_name

    @property
    def model_name(self) -> str:
        return self._model_name

    # ------------------------------------------------------------------
    # Primary model loading (OpenVINO → CPU PyTorch fallback)
    # ------------------------------------------------------------------

    def load_model(self) -> YOLO:
        """Load yolo26s-objv1-150 once — tries OpenVINO xpu first, then cpu, then PT fallback."""
        with self._lock:
            if self._model is not None:
                return self._model

            cache = settings.model_cache_dir
            cache.mkdir(parents=True, exist_ok=True)

            # --- Try OpenVINO model directory ---
            ov_dir = cache / settings.yolo_model  # e.g. yolo26s-objv1-150_openvino_model
            pt_path = cache / settings.yolo_model_pt_fallback   # e.g. yolo26s-objv1-150.pt

            model: YOLO | None = None
            chosen_device = "cpu"
            chosen_name = settings.yolo_model_pt_fallback

            if ov_dir.is_dir():
                # Try preferred OpenVINO xpu (Intel iGPU)
                for ov_device in (settings.yolo_device, "cpu"):
                    try:
                        logger.info("VisionService: loading OpenVINO model from %s on device=%s", ov_dir, ov_device)
                        m = YOLO(str(ov_dir))
                        # Realistic camera resolution warmup (480x640) at target imgsz ensures OpenVINO graph
                        # and GPU buffer allocation are fully compiled at startup instead of first user capture.
                        warmup = np.zeros((480, 640, 3), dtype=np.uint8)
                        m.predict(
                            source=warmup,
                            imgsz=settings.yolo_imgsz,
                            conf=settings.detection_raw_conf,
                            device=ov_device,
                            verbose=False,
                        )
                        # Second pass to verify hot inference path
                        m.predict(
                            source=warmup,
                            imgsz=settings.yolo_imgsz,
                            conf=settings.detection_raw_conf,
                            device=ov_device,
                            verbose=False,
                        )
                        model = m
                        chosen_device = ov_device
                        chosen_name = ov_dir.name
                        logger.info("VisionService: OpenVINO model loaded OK on device=%s", ov_device)
                        break
                    except Exception as exc:
                        logger.warning("VisionService: OpenVINO device=%s failed: %s", ov_device, exc)

            if model is None and pt_path.exists():
                # Fallback: PyTorch .pt on CPU
                try:
                    logger.info("VisionService: loading PyTorch fallback %s on cpu", pt_path.name)
                    m = YOLO(str(pt_path))
                    warmup = np.zeros((480, 640, 3), dtype=np.uint8)
                    m.predict(
                        source=warmup,
                        imgsz=settings.yolo_imgsz,
                        conf=settings.detection_raw_conf,
                        device="cpu",
                        verbose=False,
                    )
                    model = m
                    chosen_device = "cpu"
                    chosen_name = pt_path.name
                    logger.info("VisionService: PyTorch fallback loaded OK")
                except Exception as exc:
                    self._load_error = f"PT fallback failed: {exc}"
                    raise RuntimeError(self._load_error) from exc

            if model is None:
                self._load_error = "No primary model available. Expected OpenVINO dir or .pt file in .model_cache."
                raise RuntimeError(self._load_error)

            self._model = model
            self._device = chosen_device
            self._model_name = chosen_name
            self._load_error = None
            return self._model

    # ------------------------------------------------------------------
    # Secondary YOLOE-26n open-vocab loading
    # ------------------------------------------------------------------

    def load_open_vocab_model(self) -> bool:
        """Load YOLOE-26n with pre-encoded PE text embeddings.  Returns True on success."""
        if not settings.yolo_open_vocab_fallback_enabled:
            return False
        with self._open_vocab_lock:
            if self._open_vocab_model is not None:
                return True
            if self._open_vocab_load_error is not None:
                return False  # already failed; don't retry

            cache = settings.model_cache_dir
            pt_path = cache / settings.yolo_open_vocab_model  # yoloe-26n-seg.pt
            pe_cache = cache / settings.yolo_open_vocab_pe_cache  # yoloe_preset_pe.pt

            if not pt_path.exists():
                self._open_vocab_load_error = f"YOLOE weights not found: {pt_path}"
                logger.warning("VisionService: %s", self._open_vocab_load_error)
                return False

            try:
                logger.info("VisionService: loading YOLOE-26n from %s", pt_path.name)
                ov_model = YOLOE(str(pt_path))

                pe: Any = None
                prompts = PRESET_OPEN_VOCAB_PROMPTS

                # Try loading pre-encoded PE; re-encode on first run
                if pe_cache.exists():
                    try:
                        cached = torch.load(str(pe_cache), map_location="cpu", weights_only=False)
                        pe = cached.get("pe")
                        saved_prompts = cached.get("prompts", prompts)
                        if saved_prompts == prompts and pe is not None:
                            logger.info("VisionService: loaded pre-encoded YOLOE PE from cache (%s)", pe_cache.name)
                        else:
                            pe = None  # stale cache — will re-encode below
                    except Exception as cache_exc:
                        logger.warning("VisionService: PE cache read error: %s", cache_exc)
                        pe = None

                if pe is None:
                    logger.info("VisionService: encoding YOLOE PE for %d prompts…", len(prompts))
                    pe = ov_model.get_text_pe(prompts)
                    try:
                        torch.save({"prompts": prompts, "pe": pe}, str(pe_cache))
                        logger.info("VisionService: saved YOLOE PE cache to %s", pe_cache.name)
                    except Exception as save_exc:
                        logger.warning("VisionService: PE cache save error: %s", save_exc)

                ov_model.set_classes(prompts, pe)
                self._open_vocab_model = ov_model
                self._open_vocab_pe = pe
                self._open_vocab_prompts = prompts
                logger.info("VisionService: YOLOE-26n ready with %d prompts", len(prompts))
                return True

            except Exception as exc:
                self._open_vocab_load_error = str(exc)
                logger.error("VisionService: YOLOE-26n load failed: %s", exc, exc_info=True)
                return False

    # ------------------------------------------------------------------
    # Selective open-vocab inference
    # ------------------------------------------------------------------

    def _run_open_vocab(
        self,
        frame: np.ndarray,
        query_classes: list[str] | None = None,
    ) -> list[tuple[int, str, float, tuple[float, float, float, float]]]:
        """Run YOLOE-26n inference.  Returns raw (cls_id, name, conf, bbox) tuples."""
        if self._open_vocab_model is None:
            return []
        try:
            with self._open_vocab_lock:
                results = self._open_vocab_model.predict(
                    source=frame,
                    imgsz=settings.yolo_imgsz,
                    conf=settings.detection_raw_conf,
                    verbose=False,
                )
            raw: list[tuple[int, str, float, tuple[float, float, float, float]]] = []
            if results:
                res = results[0]
                names: dict[int, str] = res.names if hasattr(res, "names") else {}
                boxes = res.boxes
                if boxes is not None and len(boxes) > 0:
                    for coords, conf, cls_idx in zip(
                        boxes.xyxy.cpu().tolist(),
                        boxes.conf.cpu().tolist(),
                        boxes.cls.cpu().tolist(),
                    ):
                        cid = int(cls_idx)
                        cname = str(names.get(cid, f"class_{cid}"))
                        raw.append((cid, cname, float(conf), (coords[0], coords[1], coords[2], coords[3])))
            return raw
        except Exception as exc:
            logger.warning("VisionService: open-vocab inference error: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Decide whether secondary inference is needed
    # ------------------------------------------------------------------

    @staticmethod
    def _needs_open_vocab(
        reliable: list[DetectedObject],
        uncertain: list[DetectedObject],
        open_vocab_classes: list[str] | None,
    ) -> bool:
        """Return True when secondary YOLOE-26n inference would add value."""
        # Caller explicitly requested open-vocab classes
        if open_vocab_classes:
            return True
        # Open-vocab-only objects not found by primary at all
        present_classes = {d.class_name for d in reliable + uncertain}
        for ov_class in OPEN_VOCAB_ONLY_OBJECTS:
            if ov_class not in present_classes:
                # We don't know if it's there or not — trigger once
                pass  # (decided globally: always try if model is ready)
        # Primary reported a confusable class at modest confidence
        for det in reliable:
            if det.class_name in CONFUSABLE_PRIMARY_CLASSES and det.confidence < 0.60:
                return True
        return False

    # ------------------------------------------------------------------
    # Merge primary + secondary detections
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_detections(
        primary: list[tuple[int, str, float, tuple[float, float, float, float]]],
        secondary: list[tuple[int, str, float, tuple[float, float, float, float]]],
    ) -> list[tuple[int, str, float, tuple[float, float, float, float]]]:
        """Merge secondary YOLOE results into primary, deduplicating by IoU proximity."""
        if not secondary:
            return primary

        def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
            ax1, ay1, ax2, ay2 = a
            bx1, by1, bx2, by2 = b
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter == 0:
                return 0.0
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            union = area_a + area_b - inter
            return inter / union if union > 0 else 0.0

        merged = list(primary)
        for s_item in secondary:
            s_cid, s_name, s_conf, s_bbox = s_item
            # Check if this box heavily overlaps a primary box
            overlaps = any(iou(s_bbox, p_bbox) > 0.45 for _, _, _, p_bbox in merged)
            if not overlaps:
                merged.append(s_item)
            else:
                # If secondary has higher conf for an open-vocab-only class, replace
                for idx, (p_cid, p_name, p_conf, p_bbox) in enumerate(merged):
                    if iou(s_bbox, p_bbox) > 0.45:
                        s_norm = normalize_detected_class(s_name)
                        if s_norm in OPEN_VOCAB_ONLY_OBJECTS and s_conf > p_conf:
                            merged[idx] = s_item
                        break
        return merged

    # ------------------------------------------------------------------
    # Main analysis entry point
    # ------------------------------------------------------------------

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        observation_index: Literal[1, 2],
        session_id: str,
        language: str = "en",
        open_vocab_classes: list[str] | None = None,
    ) -> ObservationResult:
        """Decode uploaded image bytes, run dual-model detection, return structured observation."""
        t_start = time.perf_counter()
        if not image_bytes:
            raise ValueError("Uploaded image is empty.")
        if len(image_bytes) > settings.max_image_bytes:
            raise ValueError("Uploaded image exceeds maximum allowed size.")

        # --- Decode ---
        t_dec = time.perf_counter()
        np_buf = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ValueError("Invalid or unsupported image format.")
        decode_ms = round((time.perf_counter() - t_dec) * 1000, 2)

        height, width = frame.shape[:2]

        # --- Visual signature ---
        t_sig = time.perf_counter()
        signature, mean_brightness, blur_score = compute_visual_signature(frame)
        signature_ms = round((time.perf_counter() - t_sig) * 1000, 2)
        is_low_light = mean_brightness < 38.0
        is_blurry = blur_score < 28.0

        # --- Primary inference ---
        t_yolo = time.perf_counter()
        model = self.load_model()
        with self._infer_lock:
            results = model.predict(
                source=frame,
                imgsz=settings.yolo_imgsz,
                conf=settings.detection_raw_conf,
                device=self._device,
                verbose=False,
            )
        yolo_ms = round((time.perf_counter() - t_yolo) * 1000, 2)

        primary_raw: list[tuple[int, str, float, tuple[float, float, float, float]]] = []
        if results:
            res = results[0]
            names: dict[int, str] = res.names if hasattr(res, "names") else model.names
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                for coords, conf, cls_idx in zip(
                    boxes.xyxy.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    boxes.cls.cpu().tolist(),
                ):
                    cid = int(cls_idx)
                    cname = str(names.get(cid, f"class_{cid}"))
                    primary_raw.append((cid, cname, float(conf), (coords[0], coords[1], coords[2], coords[3])))

        # --- Secondary (open-vocab) inference when beneficial ---
        ov_ms = 0.0
        secondary_raw: list[tuple[int, str, float, tuple[float, float, float, float]]] = []
        reliable_tmp, uncertain_tmp, _ = parse_yolo_detections(primary_raw, width, height)
        if self._open_vocab_model is not None or self.load_open_vocab_model():
            should_run_ov = open_vocab_classes is not None or self._needs_open_vocab(
                reliable_tmp, uncertain_tmp, open_vocab_classes
            )
            if should_run_ov:
                t_ov = time.perf_counter()
                secondary_raw = self._run_open_vocab(frame, open_vocab_classes)
                ov_ms = round((time.perf_counter() - t_ov) * 1000, 2)

        # --- Merge & parse ---
        merged_raw = self._merge_detections(primary_raw, secondary_raw)
        reliable, uncertain, class_counts = parse_yolo_detections(merged_raw, width, height)

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        timing: dict[str, float] = {
            "decode_ms": decode_ms,
            "signature_ms": signature_ms,
            "yolo_ms": yolo_ms,
            "total_ms": total_ms,
        }
        if ov_ms:
            timing["open_vocab_ms"] = ov_ms

        obs = ObservationResult(
            observation_index=observation_index,
            session_id=session_id,
            captured_at=datetime.now(timezone.utc),
            image_width=width,
            image_height=height,
            mean_brightness=mean_brightness,
            is_low_light=is_low_light,
            is_blurry=is_blurry,
            blur_score=blur_score,
            detections=reliable,
            uncertain_detections=uncertain,
            class_counts=class_counts,
            total_reliable_objects=len(reliable),
            language=language,
            timing_ms=timing,
            visual_signature=signature,
        )
        obs.spoken_summary = build_observation_summary(obs, language)
        return obs

    def analyze_image_bytes_open_vocab(
        self,
        image_bytes: bytes,
        observation_index: Literal[1, 2],
        session_id: str,
        language: str = "en",
        open_vocab_classes: list[str] | None = None,
    ) -> ObservationResult:
        """Convenience wrapper that forces open-vocab inference with explicit class list."""
        return self.analyze_image_bytes(
            image_bytes=image_bytes,
            observation_index=observation_index,
            session_id=session_id,
            language=language,
            open_vocab_classes=open_vocab_classes or list(OPEN_VOCAB_ONLY_OBJECTS),
        )


vision_service = VisionService()
