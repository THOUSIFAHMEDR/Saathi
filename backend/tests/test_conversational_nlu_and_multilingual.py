"""Tests for multilingual semantic NLU, 20+ unseen paraphrases, conversational coreference,
per-utterance language switching, mixed-language queries, model reuse, and concurrency.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.languages import resolve_utterance_language
from app.main import app
from app.models.schemas import BoundingBox, DetectedObject, ObservationResult
from app.services.comparison import compare_observations
from app.services.nlu import nlu_service
from app.services.session_store import session_store
from app.services.vision import vision_service

client = TestClient(app)


def _seed_rich_session():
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
                confidence=0.88,
                bbox=BoundingBox(x1=240, y1=180, x2=420, y2=440),
                center_normalized=(0.51, 0.64),
                area_ratio=0.15,
            ),
            DetectedObject(
                class_id=63,
                class_name="laptop",
                confidence=0.84,
                bbox=BoundingBox(x1=50, y1=160, x2=210, y2=310),
                center_normalized=(0.20, 0.49),
                area_ratio=0.08,
            ),
        ],
        class_counts={"chair": 1, "laptop": 1},
        total_reliable_objects=2,
    )
    obs2 = ObservationResult(
        observation_index=2,
        session_id="default",
        captured_at=datetime.now(timezone.utc),
        image_width=640,
        image_height=480,
        mean_brightness=122.0,
        detections=[
            DetectedObject(
                class_id=56,
                class_name="chair",
                confidence=0.89,
                bbox=BoundingBox(x1=245, y1=180, x2=425, y2=440),
                center_normalized=(0.52, 0.64),
                area_ratio=0.15,
            ),
            DetectedObject(
                class_id=0,
                class_name="person",
                confidence=0.91,
                bbox=BoundingBox(x1=430, y1=80, x2=600, y2=460),
                center_normalized=(0.80, 0.56),
                area_ratio=0.21,
            ),
        ],
        class_counts={"chair": 1, "person": 1},
        total_reliable_objects=2,
    )
    session_store.set_observation("default", obs1)
    session_store.set_observation("default", obs2)
    comp = compare_observations(obs1, obs2, language="en")
    session_store.set_comparison("default", comp)


@pytest.mark.parametrize(
    "utterance,expected_intent_or_cmd",
    [
        ("What is around me?", {"start_awareness", "check_again", "follow_up"}),
        ("Can you describe my surroundings?", {"start_awareness", "check_again", "follow_up"}),
        ("Is anyone here?", {"follow_up"}),
        ("Can you see a chair?", {"follow_up"}),
        ("Is there a laptop nearby?", {"follow_up"}),
        ("Is that object still visible?", {"follow_up"}),
        ("Has anything disappeared?", {"check_again", "follow_up"}),
        ("Are there more people than before?", {"check_again", "follow_up"}),
        ("What was there earlier?", {"follow_up"}),
        ("Check my surroundings again.", {"check_again"}),
        ("Tell me something useful about this place.", {"follow_up"}),
        ("Explain that again.", {"clarify", "repeat"}),
        ("What do you mean?", {"clarify", "repeat"}),
        ("Speak more slowly.", {"speak_slowly"}),
        ("Could you tell me what is in front of me right now?", {"start_awareness", "check_again", "follow_up"}),
        ("Do you spot a bottle anywhere?", {"follow_up"}),
        ("Where is the chair positioned?", {"follow_up"}),
        ("Has anything gone missing since earlier?", {"check_again", "follow_up"}),
        ("Could you clarify your previous answer?", {"clarify", "repeat"}),
        ("Chair ಇನ್ನೂ ಇದೆಯಾ?", {"follow_up"}),
        ("कितने people हैं?", {"follow_up"}),
        ("Laptop ಕಾಣಿಸುತ್ತಿದೆಯಾ?", {"follow_up"}),
    ],
)
def test_twenty_plus_unseen_paraphrases_understood(utterance, expected_intent_or_cmd):
    analysis = nlu_service.analyze(
        utterance,
        session_active=True,
        has_observation=True,
        last_referenced_class="chair",
    )
    assert analysis.command_intent in expected_intent_or_cmd, (
        f"Utterance {utterance!r} -> {analysis.command_intent} ({analysis.semantic_intent})"
    )


def test_contextual_coreference_chair_then_is_it_still_there():
    _seed_rich_session()

    r1 = client.post("/api/ask", json={"question": "Can you see a chair?", "session_id": "default"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["answered_from_data"] is True
    assert d1["referenced_class"] == "chair"
    assert "chair" in d1["answer"].lower()

    # Follow-up uses pronoun 'it' and should resolve to 'chair'
    r2 = client.post("/api/ask", json={"question": "Is it still there?", "session_id": "default"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["answered_from_data"] is True
    assert d2["referenced_class"] == "chair"
    assert "chair" in d2["answer"].lower()

    # Clarification follow-up
    r3 = client.post("/api/ask", json={"question": "Explain that again.", "session_id": "default"})
    assert r3.status_code == 200
    assert r3.json()["answered_from_data"] is True
    assert "chair" in r3.json()["answer"].lower()


def test_place_summary_previous_disappeared_and_natural_limitation():
    _seed_rich_session()

    r_place = client.post(
        "/api/ask",
        json={"question": "Tell me something useful about this place.", "session_id": "default"},
    )
    assert r_place.status_code == 200
    assert "person" in r_place.json()["answer"].lower() or "chair" in r_place.json()["answer"].lower()

    r_prev = client.post(
        "/api/ask",
        json={"question": "What was there earlier?", "session_id": "default"},
    )
    assert r_prev.status_code == 200
    assert "laptop" in r_prev.json()["answer"].lower()

    r_gone = client.post(
        "/api/ask",
        json={"question": "Has anything disappeared?", "session_id": "default"},
    )
    assert r_gone.status_code == 200
    assert "laptop" in r_gone.json()["answer"].lower()

    # Natural limitation message instead of old command-menu fallback
    r_color = client.post(
        "/api/ask",
        json={"question": "What color is the chair?", "session_id": "default"},
    )
    assert r_color.status_code == 200
    ans_color = r_color.json()["answer"].lower()
    assert "try asking 'what changed?'" not in ans_color
    assert "cannot verify colors" in ans_color or "object detection" in ans_color


def test_per_utterance_language_switching_and_mixed_language():
    # English -> Hindi -> Kannada -> English without session restart
    d1, r1, _ = resolve_utterance_language("Start awareness", "en", 0.96, "en")
    assert (d1, r1) == ("en", "en")

    # Even if Whisper gives low confidence on Hindi script, Devanagari resolves to 'hi'
    d2, r2, _ = resolve_utterance_language("मेरे आसपास क्या है?", "en", 0.30, "en")
    assert (d2, r2) == ("hi", "hi")

    # Kannada utterance switches immediately from Hindi to Kannada
    d3, r3, _ = resolve_utterance_language("ನನ್ನ ಮುಂದೆ ಏನಿದೆ?", "kn", 0.62, "hi")
    assert (d3, r3) == ("kn", "kn")

    # Mixed-language Kannada/English question resolves to 'kn'
    d4, r4, _ = resolve_utterance_language("Chair ಇನ್ನೂ ಇದೆಯಾ?", "en", 0.72, "en")
    assert (d4, r4) == ("kn", "kn")

    # Mixed-language Hindi/English question resolves to 'hi'
    d5, r5, _ = resolve_utterance_language("कितने people हैं?", "en", 0.65, "en")
    assert (d5, r5) == ("hi", "hi")

    # Switching back to English retains environmental context
    _seed_rich_session()
    session_store.set_language("default", "kn")
    r_kn = client.post(
        "/api/ask",
        json={"question": "Chair ಇನ್ನೂ ಇದೆಯಾ?", "session_id": "default", "language": "kn"},
    )
    assert r_kn.status_code == 200
    assert r_kn.json()["language"] == "kn"
    assert "ಕುರ್ಚಿ" in r_kn.json()["answer"]

    r_en = client.post(
        "/api/ask",
        json={"question": "Is it still there?", "session_id": "default", "language": "en"},
    )
    assert r_en.status_code == 200
    assert r_en.json()["language"] == "en"
    assert "chair" in r_en.json()["answer"].lower()


def test_model_reuse_and_concurrent_requests():
    m1 = vision_service.load_model()
    m2 = vision_service.load_model()
    assert m1 is m2

    _seed_rich_session()
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    jpg = enc.tobytes()

    def call_ask(idx: int) -> int:
        res = client.post(
            "/api/ask",
            json={"question": f"Can you see a chair? ({idx})", "session_id": "default"},
        )
        return res.status_code

    def call_obs() -> int:
        res = client.post(
            "/api/observations",
            files={"image": ("f.jpg", jpg, "image/jpeg")},
            data={"observation_index": "1", "session_id": "concurrent-sess", "language": "en"},
        )
        return res.status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(call_ask, i) for i in range(4)] + [pool.submit(call_obs)]
        statuses = [f.result() for f in futures]

    assert all(code == 200 for code in statuses)
    session_store.stop_and_clear("concurrent-sess")


def test_natural_command_variations():
    """Verify natural variations requested in diagnostics:
    - Capture again.
    - Look again.
    - Scan again.
    - Take another look.
    - Check my surroundings.
    - Can you look once more?
    - Tell me what is here.
    - Has anything changed?
    """
    check_again_queries = [
        "Capture again.",
        "Look again.",
        "Scan again.",
        "Take another look.",
        "Can you look once more?",
        "Has anything changed?",
    ]
    for q in check_again_queries:
        analysis = nlu_service.analyze(q, session_active=True, has_observation=True)
        assert analysis.command_intent == "check_again", (
            f"Expected check_again for {q!r}, got {analysis.command_intent} ({analysis.semantic_intent})"
        )

    surroundings_queries = [
        "Check my surroundings.",
        "Tell me what is here.",
    ]
    for q in surroundings_queries:
        analysis = nlu_service.analyze(q, session_active=False, has_observation=False)
        assert analysis.command_intent == "start_awareness" or analysis.semantic_intent == "describe_surroundings", (
            f"Expected surroundings/awareness for {q!r}, got {analysis.command_intent} ({analysis.semantic_intent})"
        )


def test_multi_signal_language_classification_prevents_false_hindi():
    """Ensure English sentences with Indian accent are recognized as English,
    even when Whisper acoustic predicts 'hi' with high probability.
    Simultaneously verify romanized Indic, code-mixed, and native script utterances.
    """
    from app.languages import classify_utterance_language

    # Test 1 from user physical diagnostics: "capture again"
    res1 = classify_utterance_language("capture again", whisper_lang="hi", whisper_prob=0.85)
    assert res1.detected_language == "en"
    assert res1.response_language == "en"
    assert res1.reason == "transcript_lexical_english"

    # Test 2 from user physical diagnostics: "ok, start awareness"
    res2 = classify_utterance_language("ok, start awareness", whisper_lang="hi", whisper_prob=0.5796)
    assert res2.detected_language == "en"
    assert res2.response_language == "en"
    assert res2.reason == "transcript_lexical_english"

    # Romanized Hindi
    res3 = classify_utterance_language("kya badla hai?", whisper_lang="en", whisper_prob=0.40)
    assert res3.detected_language == "hi"
    assert res3.response_language == "hi"

    # Romanized Kannada
    res4 = classify_utterance_language("nanna suttamutta enide?", whisper_lang="en", whisper_prob=0.40)
    assert res4.detected_language == "kn"
    assert res4.response_language == "kn"

    # Code-mixed with loan noun
    res5 = classify_utterance_language("Laptop kanisuttideya?", whisper_lang="en", whisper_prob=0.50)
    assert res5.detected_language == "kn"
    assert res5.response_language == "kn"

    # Native scripts
    res6 = classify_utterance_language("चारों ओर देखो", whisper_lang="hi", whisper_prob=0.90)
    assert res6.detected_language == "hi"
    assert res6.reason == "devanagari_script"

    res7 = classify_utterance_language("ನನ್ನ ಸುತ್ತಮುತ್ತ ಏನಿದೆ?", whisper_lang="kn", whisper_prob=0.95)
    assert res7.detected_language == "kn"
    assert res7.reason == "kannada_script"


def test_spoken_responses_eliminate_technical_jargon():
    """Verify responses do not expose observation numbers or technical comparison terminology."""
    from app.services.response_builder import build_comparison_summary, build_observation_summary

    _seed_rich_session()
    state = session_store.get_or_create("default")
    assert state.observation_1 is not None
    assert state.comparison is not None

    obs_summary = build_observation_summary(state.observation_1, "en")
    assert "observation 1" not in obs_summary.lower()
    assert "observation 2" not in obs_summary.lower()
    assert "i see" in obs_summary.lower()

    comp_summary = build_comparison_summary(state.comparison, "en")
    assert "object-level" not in comp_summary.lower()
    assert "between the two views" not in comp_summary.lower()
    assert "changes noticed" in comp_summary.lower() or "no changes noticed" in comp_summary.lower()


def test_diagnostic_telemetry_via_text_intent():
    """Verify rich diagnostic fields are returned in transcription payload."""
    r = client.post("/api/debug/text-intent", json={"text": "Capture again", "session_id": "default"})
    assert r.status_code == 200
    d = r.json()
    assert d["detected_language"] == "en"
    assert d["recognized_command"] == "check_again"
    assert "whisper_language" in d
    assert "transcript_language" in d
    assert "retry_attempted" in d
    assert "language_selection_reason" in d
    assert "build_id" in d

