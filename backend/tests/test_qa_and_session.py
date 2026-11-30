"""Tests for grounded follow-up Q&A and session lifecycle/cleanup."""

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import BoundingBox, DetectedObject, ObservationResult
from app.services.comparison import compare_observations
from app.services.session_store import session_store

client = TestClient(app)


def _seed_observations():
    session_store.start_session("default", "en")
    obs1 = ObservationResult(
        observation_index=1,
        session_id="default",
        captured_at=datetime.now(timezone.utc),
        image_width=640,
        image_height=480,
        mean_brightness=120.0,
        detections=[
            DetectedObject(
                class_id=56,
                class_name="chair",
                confidence=0.86,
                bbox=BoundingBox(x1=0, y1=0, x2=100, y2=100),
            )
        ],
        class_counts={"chair": 1},
        total_reliable_objects=1,
    )
    obs2 = ObservationResult(
        observation_index=2,
        session_id="default",
        captured_at=datetime.now(timezone.utc),
        image_width=640,
        image_height=480,
        mean_brightness=120.0,
        detections=[
            DetectedObject(
                class_id=56,
                class_name="chair",
                confidence=0.84,
                bbox=BoundingBox(x1=0, y1=0, x2=100, y2=100),
            ),
            DetectedObject(
                class_id=0,
                class_name="person",
                confidence=0.91,
                bbox=BoundingBox(x1=150, y1=50, x2=300, y2=400),
            ),
            DetectedObject(
                class_id=0,
                class_name="person",
                confidence=0.80,
                bbox=BoundingBox(x1=320, y1=60, x2=450, y2=410),
            ),
        ],
        class_counts={"chair": 1, "person": 2},
        total_reliable_objects=3,
    )
    session_store.set_observation("default", obs1)
    session_store.set_observation("default", obs2)
    comp = compare_observations(obs1, obs2, language="en")
    session_store.set_comparison("default", comp)


def test_grounded_follow_up_answers():
    _seed_observations()

    r_changed = client.post("/api/ask", json={"question": "What changed?", "session_id": "default"})
    assert r_changed.status_code == 200
    assert "2 people now visible" in r_changed.json()["answer"]

    r_visible = client.post("/api/ask", json={"question": "What objects are visible?", "session_id": "default"})
    assert r_visible.status_code == 200
    assert "2 people" in r_visible.json()["answer"]
    assert "1 chair" in r_visible.json()["answer"]

    r_people = client.post("/api/ask", json={"question": "How many people are detected?", "session_id": "default"})
    assert r_people.status_code == 200
    assert "2 people" in r_people.json()["answer"]

    r_new = client.post("/api/ask", json={"question": "Did anything new appear?", "session_id": "default"})
    assert r_new.status_code == 200
    assert "2 people" in r_new.json()["answer"]

    r_second = client.post(
        "/api/ask",
        json={"question": "What did you detect in the second observation?", "session_id": "default"},
    )
    assert r_second.status_code == 200
    assert "2 people" in r_second.json()["answer"]


def test_out_of_scope_safety_question_refuses_hallucination():
    _seed_observations()
    resp = client.post(
        "/api/ask",
        json={"question": "Is the road safe to cross and is the seat available?", "session_id": "default"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["answered_from_data"] is False
    assert "cannot verify" in data["answer"].lower()
    assert "safe" in data["answer"].lower()


def test_stop_session_clears_all_observation_and_comparison_data():
    _seed_observations()
    before = client.get("/api/session/default").json()
    assert before["has_observation_1"] is True
    assert before["has_observation_2"] is True
    assert before["has_comparison"] is True

    stop_resp = client.post("/api/session/stop", json={"session_id": "default"})
    assert stop_resp.status_code == 200
    after = stop_resp.json()
    assert after["status"] == "idle"
    assert after["has_observation_1"] is False
    assert after["has_observation_2"] is False
    assert after["has_comparison"] is False
    assert after["observation_1"] is None
    assert after["observation_2"] is None
    assert after["comparison"] is None

    ask_after = client.post("/api/ask", json={"question": "What changed?", "session_id": "default"})
    assert ask_after.status_code == 200
    assert ask_after.json()["answered_from_data"] is False


def test_sliding_baseline_promotion():
    _seed_observations()
    obs3 = ObservationResult(
        observation_index=2,
        session_id="default",
        captured_at=datetime.now(timezone.utc),
        image_width=640,
        image_height=480,
        mean_brightness=120.0,
        detections=[
            DetectedObject(
                class_id=56,
                class_name="chair",
                confidence=0.85,
                bbox=BoundingBox(x1=0, y1=0, x2=100, y2=100),
            ),
            DetectedObject(
                class_id=0,
                class_name="person",
                confidence=0.90,
                bbox=BoundingBox(x1=150, y1=50, x2=300, y2=400),
            ),
        ],
        class_counts={"chair": 1, "person": 1},
        total_reliable_objects=2,
    )
    session_store.set_observation("default", obs3, promote_previous=True)
    state = session_store.get_or_create("default")
    assert state.observation_1 is not None
    assert state.observation_1.observation_index == 1
    assert state.observation_1.class_counts == {"chair": 1, "person": 2}
    assert state.observation_2 is not None
    assert state.observation_2.class_counts == {"chair": 1, "person": 1}


def test_spatial_left_right_query():
    _seed_observations()
    state = session_store.get_or_create("default")
    # Set explicit spatial coordinate for chair on the left
    if state.observation_2 and state.observation_2.detections:
        state.observation_2.detections[0].center_normalized = (0.08, 0.1)

    r_left = client.post("/api/ask", json={"question": "What is on my left?", "session_id": "default"})
    assert r_left.status_code == 200
    d_left = r_left.json()
    assert "chair" in d_left["answer"].lower()
    assert "left" in d_left["answer"].lower()
    assert d_left["observation_age_seconds"] is not None

    r_right = client.post("/api/ask", json={"question": "What is on the right?", "session_id": "default"})
    assert r_right.status_code == 200
    assert "right" in r_right.json()["answer"].lower()


def test_anything_else_query():
    _seed_observations()
    # First query about chair
    client.post("/api/ask", json={"question": "Can you see a chair?", "session_id": "default"})
    # Follow-up asking about what else is there
    r_else = client.post("/api/ask", json={"question": "Anything else?", "session_id": "default"})
    assert r_else.status_code == 200
    d_else = r_else.json()
    assert "person" in d_else["answer"].lower() or "people" in d_else["answer"].lower()
    assert d_else["answered_from_data"] is True
