"""Evidence-based comparison service between two real camera observations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

import numpy as np

from app.config import settings
from app.models.schemas import (
    ComparisonResult,
    DetectedObject,
    ObjectChange,
    ObservationResult,
    SceneVisualSignature,
)
from app.services.response_builder import build_angle_warning, build_comparison_summary


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 1.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return 1.0
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))


def compute_scene_similarity(
    sig1: SceneVisualSignature | None,
    sig2: SceneVisualSignature | None,
) -> tuple[float, bool, str | None]:
    """Estimate whether the camera viewpoint shifted substantially between observations."""
    if sig1 is None or sig2 is None:
        return 1.0, False, None

    luma_sim = _cosine_similarity(sig1.grid_luma, sig2.grid_luma)
    hist_sim = _cosine_similarity(sig1.color_hist, sig2.color_hist)
    combined = round(0.55 * luma_sim + 0.45 * hist_sim, 4)

    brightness_jump = abs(sig1.mean_brightness - sig2.mean_brightness)
    shifted = (
        combined < settings.scene_similarity_warning_threshold
        and brightness_jump < settings.brightness_shift_warning_threshold
    ) or combined < 0.30

    warning = (
        f"Visual scene similarity dropped to {combined:.2f}; camera position or angle may have moved."
        if shifted
        else None
    )
    return combined, shifted, warning


def _avg_confidence(detections: list[DetectedObject], class_name: str) -> float:
    vals = [d.confidence for d in detections if d.class_name == class_name]
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 4)


def compare_observations(
    obs1: ObservationResult,
    obs2: ObservationResult,
    language: str = "en",
) -> ComparisonResult:
    """Compare two structured ObservationResult objects without fabricating or extrapolating facts."""
    similarity, camera_shifted, _ = compute_scene_similarity(
        obs1.visual_signature, obs2.visual_signature
    )

    uncertainty_reasons: list[str] = []
    if camera_shifted:
        uncertainty_reasons.append("Camera angle or framing changed substantially between views.")
    if obs1.is_blurry or obs2.is_blurry:
        uncertainty_reasons.append("One or both captured frames appear blurry.")
    if obs1.is_low_light or obs2.is_low_light:
        uncertainty_reasons.append("Low lighting reduced detection certainty.")

    all_classes = sorted(set(obs1.class_counts.keys()) | set(obs2.class_counts.keys()))
    changes: list[ObjectChange] = []
    unchanged: list[ObjectChange] = []
    uncertain_classes: set[str] = set()

    for cls_name in all_classes:
        c1 = obs1.class_counts.get(cls_name, 0)
        c2 = obs2.class_counts.get(cls_name, 0)
        avg1 = _avg_confidence(obs1.detections, cls_name)
        avg2 = _avg_confidence(obs2.detections, cls_name)

        # Check if a class only barely cleared threshold or appears in uncertain detections on the other side
        uncertain_in_1 = any(d.class_name == cls_name for d in obs1.uncertain_detections)
        uncertain_in_2 = any(d.class_name == cls_name for d in obs2.uncertain_detections)

        if c1 == 0 and c2 > 0:
            if uncertain_in_1 and avg2 < settings.detection_high_conf:
                uncertain_classes.add(cls_name)
                continue
            changes.append(
                ObjectChange(
                    class_name=cls_name,
                    change_type="appeared",
                    count_before=0,
                    count_after=c2,
                    delta=c2,
                    avg_confidence_before=0.0,
                    avg_confidence_after=avg2,
                )
            )
        elif c1 > 0 and c2 == 0:
            if uncertain_in_2 and avg1 < settings.detection_high_conf:
                uncertain_classes.add(cls_name)
                continue
            changes.append(
                ObjectChange(
                    class_name=cls_name,
                    change_type="disappeared",
                    count_before=c1,
                    count_after=0,
                    delta=-c1,
                    avg_confidence_before=avg1,
                    avg_confidence_after=0.0,
                )
            )
        elif c2 > c1:
            if avg2 < settings.detection_high_conf and uncertain_in_1:
                uncertain_classes.add(cls_name)
                continue
            changes.append(
                ObjectChange(
                    class_name=cls_name,
                    change_type="increased",
                    count_before=c1,
                    count_after=c2,
                    delta=c2 - c1,
                    avg_confidence_before=avg1,
                    avg_confidence_after=avg2,
                )
            )
        elif c2 < c1:
            if avg1 < settings.detection_high_conf and uncertain_in_2:
                uncertain_classes.add(cls_name)
                continue
            changes.append(
                ObjectChange(
                    class_name=cls_name,
                    change_type="decreased",
                    count_before=c1,
                    count_after=c2,
                    delta=c2 - c1,
                    avg_confidence_before=avg1,
                    avg_confidence_after=avg2,
                )
            )
        else:
            unchanged.append(
                ObjectChange(
                    class_name=cls_name,
                    change_type="unchanged",
                    count_before=c1,
                    count_after=c2,
                    delta=0,
                    avg_confidence_before=avg1,
                    avg_confidence_after=avg2,
                )
            )

    # Also track classes that only appeared in uncertain detections (< report_conf)
    for det in obs1.uncertain_detections + obs2.uncertain_detections:
        if det.class_name not in all_classes:
            uncertain_classes.add(det.class_name)

    if uncertain_classes:
        uncertainty_reasons.append(
            f"Low-confidence detections excluded from alerts: {', '.join(sorted(uncertain_classes))}."
        )

    # Determine overall reliability
    has_reliable_detections = bool(obs1.detections or obs2.detections)
    reliability: Literal["high", "moderate", "low", "uncertain"]
    if not has_reliable_detections and (uncertain_classes or obs1.is_low_light or obs2.is_low_light or obs1.is_blurry or obs2.is_blurry):
        reliability = "uncertain"
    elif camera_shifted:
        reliability = "low"
    elif obs1.is_blurry or obs2.is_blurry or obs1.is_low_light or obs2.is_low_light:
        reliability = "moderate"
    elif changes and all(
        max(ch.avg_confidence_before, ch.avg_confidence_after) >= settings.detection_high_conf
        for ch in changes
    ):
        reliability = "high"
    elif changes:
        reliability = "moderate"
    elif uncertain_classes and not unchanged:
        reliability = "uncertain"
    else:
        reliability = "high"

    has_meaningful_change = bool(changes) and reliability != "uncertain"

    angle_warning = build_angle_warning(language) if camera_shifted else None
    result = ComparisonResult(
        session_id=obs1.session_id,
        compared_at=datetime.now(timezone.utc),
        reliability=reliability,
        camera_shifted=camera_shifted,
        scene_similarity_score=similarity,
        angle_warning=angle_warning,
        uncertainty_reasons=uncertainty_reasons,
        changes=changes if has_meaningful_change else [],
        unchanged_classes=unchanged,
        uncertain_classes=sorted(uncertain_classes),
        has_meaningful_change=has_meaningful_change,
        language=language,
    )
    result.spoken_summary = build_comparison_summary(result, language)
    return result
