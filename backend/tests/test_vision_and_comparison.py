"""Isolated unit tests for YOLO detection parsing and comparison logic."""

from datetime import datetime, timezone

from app.models.schemas import (
    BoundingBox,
    DetectedObject,
    ObservationResult,
    SceneVisualSignature,
)
from app.services.comparison import compare_observations
from app.services.vision import parse_yolo_detections


def _make_obs(
    idx: int,
    detections: list[DetectedObject],
    uncertain: list[DetectedObject] | None = None,
    grid_luma: list[float] | None = None,
    color_hist: list[float] | None = None,
    is_blurry: bool = False,
    is_low_light: bool = False,
) -> ObservationResult:
    counts: dict[str, int] = {}
    for d in detections:
        counts[d.class_name] = counts.get(d.class_name, 0) + 1
    sig = SceneVisualSignature(
        grid_luma=grid_luma or [0.125] * 64,
        color_hist=color_hist or [0.2] * 32,
        edge_density=0.08,
        mean_brightness=120.0,
    )
    return ObservationResult(
        observation_index=idx,
        session_id="default",
        captured_at=datetime.now(timezone.utc),
        image_width=640,
        image_height=480,
        mean_brightness=120.0,
        is_low_light=is_low_light,
        is_blurry=is_blurry,
        blur_score=100.0,
        detections=detections,
        uncertain_detections=uncertain or [],
        class_counts=counts,
        total_reliable_objects=len(detections),
        visual_signature=sig,
    )


def _det(name: str, conf: float, class_id: int = 0) -> DetectedObject:
    return DetectedObject(
        class_id=class_id,
        class_name=name,
        confidence=conf,
        bbox=BoundingBox(x1=10.0, y1=10.0, x2=100.0, y2=200.0),
    )


def test_parse_yolo_detections_applies_confidence_thresholds():
    raw = [
        (0, "person", 0.86, (10.0, 20.0, 210.0, 420.0)),
        (39, "bottle", 0.31, (300.0, 100.0, 340.0, 220.0)),  # uncertain (< 0.40)
        (56, "chair", 0.15, (400.0, 200.0, 500.0, 400.0)),   # below raw floor (< 0.25)
    ]
    reliable, uncertain, counts = parse_yolo_detections(raw, 640, 480)
    assert len(reliable) == 1
    assert reliable[0].class_name == "person"
    assert counts == {"person": 1}
    assert len(uncertain) == 1
    assert uncertain[0].class_name == "bottle"


def test_new_object_detected():
    obs1 = _make_obs(1, [_det("chair", 0.82, 56)])
    obs2 = _make_obs(2, [_det("chair", 0.81, 56), _det("person", 0.88, 0)])
    comp = compare_observations(obs1, obs2, language="en")
    assert comp.has_meaningful_change is True
    assert comp.reliability == "high"
    assert len(comp.changes) == 1
    assert comp.changes[0].class_name == "person"
    assert comp.changes[0].change_type == "appeared"
    assert "person now visible" in comp.spoken_summary.lower()


def test_object_count_increase_and_decrease():
    obs1 = _make_obs(
        1,
        [_det("person", 0.85, 0), _det("bottle", 0.78, 39), _det("bottle", 0.72, 39)],
    )
    obs2 = _make_obs(
        2,
        [_det("person", 0.86, 0), _det("person", 0.79, 0), _det("bottle", 0.81, 39)],
    )
    comp = compare_observations(obs1, obs2, language="en")
    assert comp.has_meaningful_change is True
    by_class = {c.class_name: c for c in comp.changes}
    assert by_class["person"].change_type == "increased"
    assert by_class["person"].delta == 1
    assert by_class["bottle"].change_type == "decreased"
    assert by_class["bottle"].delta == -1


def test_no_meaningful_change():
    obs1 = _make_obs(1, [_det("chair", 0.84, 56)])
    obs2 = _make_obs(2, [_det("chair", 0.80, 56)])
    comp = compare_observations(obs1, obs2, language="en")
    assert comp.has_meaningful_change is False
    assert comp.changes == []
    assert len(comp.unchanged_classes) == 1
    assert "no changes noticed" in comp.spoken_summary.lower() or "no meaningful object-level changes" in comp.spoken_summary.lower()


def test_low_confidence_uncertain_comparison_suppresses_noisy_alerts():
    obs1 = _make_obs(1, [], uncertain=[_det("cup", 0.30, 41)], is_low_light=True)
    obs2 = _make_obs(2, [], uncertain=[_det("bottle", 0.28, 39)], is_low_light=True)
    comp = compare_observations(obs1, obs2, language="en")
    assert comp.reliability == "uncertain"
    assert comp.has_meaningful_change is False
    assert comp.changes == []
    assert set(comp.uncertain_classes) == {"bottle", "cup"}
    assert "confidence is too low" in comp.spoken_summary.lower()


def test_camera_angle_shift_triggers_warning():
    luma1 = [1.0 if i < 32 else 0.0 for i in range(64)]
    luma2 = [0.0 if i < 32 else 1.0 for i in range(64)]
    hist1 = [1.0 if i < 16 else 0.0 for i in range(32)]
    hist2 = [0.0 if i < 16 else 1.0 for i in range(32)]

    obs1 = _make_obs(1, [_det("chair", 0.85, 56)], grid_luma=luma1, color_hist=hist1)
    obs2 = _make_obs(2, [_det("person", 0.85, 0)], grid_luma=luma2, color_hist=hist2)
    comp = compare_observations(obs1, obs2, language="en")
    assert comp.camera_shifted is True
    assert comp.reliability == "low"
    assert comp.angle_warning is not None
    assert "shifted" in comp.spoken_summary.lower()


def test_vision_vocab_normalization_and_thresholds():
    from app.services.vision_vocab import get_class_report_threshold, normalize_detected_class
    from app.services.response_builder import build_observation_summary

    assert normalize_detected_class("head phone") == "headphones"
    assert normalize_detected_class("Power Adapter Charger") == "charger"
    assert normalize_detected_class("pen/pencil") == "pen"
    assert get_class_report_threshold("cell phone", 0.40) == 0.56
    assert get_class_report_threshold("headphones", 0.40) == 0.28

    raw = [
        (120, "head phone", 0.37, (100.0, 100.0, 300.0, 300.0)),
        (67, "cell phone", 0.45, (320.0, 120.0, 420.0, 260.0)),  # below 0.56 threshold -> uncertain
    ]
    reliable, uncertain, counts = parse_yolo_detections(raw, 640, 480)
    assert [d.class_name for d in reliable] == ["headphones"]
    assert counts == {"headphones": 1}
    assert [d.class_name for d in uncertain] == ["cell phone"]

    obs = _make_obs(1, reliable, uncertain=uncertain)
    summary = build_observation_summary(obs, "en")
    assert "headphones" in summary.lower()
    assert "cell phone" not in summary.lower()
