"""Tests for API health, capabilities, validation, and error handling."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("ok", "degraded")
    assert data["privacy_mode"] == "in-memory-session-only"
    assert "git_commit" in data
    assert "build_id" in data
    assert "server_started_at" in data
    assert data["models"]["configured_device"] == "cpu"
    assert data["models"]["vision_model"] in (
        "yolo26s-objv1-150_openvino_model",
        "yolo26s-objv1-150.pt",
        "yolo11n.pt",
    )
    assert data["models"]["speech_model"] == "faster-whisper-base"


def test_tts_evaluation_endpoint():
    resp = client.get("/api/tts/evaluation")
    assert resp.status_code == 200
    data = resp.json()
    assert "mms_tts" in data["engines"]
    assert "espeak_ng" in data["engines"]
    assert "piper" in data["engines"]
    assert "platform_sapi" in data["engines"]
    assert data["engines"]["mms_tts"]["kannada_supported"] is True
    assert data["engines"]["espeak_ng"]["kannada_supported"] is True
    assert data["engines"]["mms_tts"]["intelligibility_score"] >= 4.0
    assert data["engines"]["espeak_ng"]["typical_latency_ms"] <= 30


def test_capabilities_endpoint_lists_all_22_eighth_schedule_languages():
    resp = client.get("/api/capabilities")
    assert resp.status_code == 200
    data = resp.json()
    assert data["eighth_schedule_count"] == 22
    assert set(data["demonstrable_languages"]) == {"en", "hi", "kn"}

    # Ensure non-demonstrable languages are never falsely marked demonstrable or fully supported
    langs = {entry["code"]: entry for entry in data["languages"]}
    assert len(langs) == 23  # 22 Eighth Schedule + English
    for code, entry in langs.items():
        if code not in ("en", "hi", "kn"):
            assert entry["demonstrable"] is False
            assert entry["speech_output"]["templates_available"] is False
            assert entry["offline_available"]["templates_available"] is False


def test_compare_without_observations_returns_400():
    resp = client.post("/api/compare", json={"session_id": "default"})
    assert resp.status_code == 400
    assert "Both observation 1 and observation 2" in resp.json()["detail"]


def test_observation_rejects_empty_and_invalid_image():
    resp_empty = client.post(
        "/api/observations",
        files={"image": ("empty.jpg", b"", "image/jpeg")},
        data={"observation_index": "1", "session_id": "default"},
    )
    assert resp_empty.status_code == 400

    resp_bad = client.post(
        "/api/observations",
        files={"image": ("bad.jpg", b"not-an-image-bytes", "image/jpeg")},
        data={"observation_index": "1", "session_id": "default"},
    )
    assert resp_bad.status_code == 400


def test_observation_rejects_paused_session():
    client.post("/api/session/start", json={"session_id": "default"})
    client.post("/api/session/pause", json={"session_id": "default"})
    resp = client.post(
        "/api/observations",
        files={"image": ("frame.jpg", b"fake-bytes", "image/jpeg")},
        data={"observation_index": "1", "session_id": "default"},
    )
    assert resp.status_code == 409


def test_session_language_validation():
    resp = client.post("/api/session/language", json={"session_id": "default"})
    assert resp.status_code == 422


def test_session_stop_is_idempotent_with_empty_or_already_stopped_session():
    # Stop with no body at all
    r_nobody = client.post("/api/session/stop")
    assert r_nobody.status_code == 200
    assert r_nobody.json()["status"] == "idle"

    # Stop with empty JSON and whitespace session_id
    r_empty = client.post("/api/session/stop", json={"session_id": "   "})
    assert r_empty.status_code == 200
    assert r_empty.json()["session_id"] == "default"

    # Stop an unknown or already stopped session repeatedly
    r_unknown_1 = client.post("/api/session/stop", json={"session_id": "never-started"})
    r_unknown_2 = client.post("/api/session/stop", json={"session_id": "never-started"})
    assert r_unknown_1.status_code == 200
    assert r_unknown_2.status_code == 200
    assert r_unknown_2.json()["status"] == "idle"
