"""Tests for speech upload validation, language detection handling, and command recognition."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.languages import LANGUAGE_REGISTRY, parse_voice_command
from app.main import app
from app.models.schemas import TranscriptionResult
from app.services.speech import SpeechAudioError, speech_service

client = TestClient(app)


def test_transcribe_rejects_empty_audio():
    resp = client.post(
        "/api/transcribe",
        files={"audio": ("empty.webm", b"", "audio/webm")},
        data={"session_id": "default"},
    )
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()


def test_transcribe_rejects_unsupported_format():
    resp = client.post(
        "/api/transcribe",
        files={"audio": ("clip.txt", b"hello", "text/plain")},
        data={"session_id": "default"},
    )
    assert resp.status_code == 400
    assert "unsupported" in resp.json()["detail"].lower()


def test_transcribe_rejects_corrupt_wav_bytes():
    resp = client.post(
        "/api/transcribe",
        files={"audio": ("bad.wav", b"RIFF0000WAVEcorrupt", "audio/wav")},
        data={"session_id": "default"},
    )
    assert resp.status_code == 400


def test_transcribe_surfaces_unclear_speech_error():
    with patch.object(
        speech_service,
        "transcribe_audio_bytes",
        side_effect=SpeechAudioError("No clear speech detected in the recording."),
    ):
        resp = client.post(
            "/api/transcribe",
            files={"audio": ("silent.wav", b"1234", "audio/wav")},
            data={"session_id": "default"},
        )
    assert resp.status_code == 400
    assert "no clear speech" in resp.json()["detail"].lower()


def test_transcribe_updates_session_active_language_on_hindi_speech():
    mock_result = TranscriptionResult(
        session_id="default",
        text="जागरूकता शुरू करो",
        detected_language="hi",
        detected_language_name="Hindi",
        language_confidence=0.94,
        duration_seconds=1.8,
        recognized_command="start_awareness",
        target_language=None,
        active_language="hi",
        language_supported_for_speech_templates=True,
    )
    with patch.object(speech_service, "transcribe_audio_bytes", return_value=mock_result):
        resp = client.post(
            "/api/transcribe",
            files={"audio": ("cmd.webm", b"dummy-audio", "audio/webm")},
            data={"session_id": "default"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["detected_language"] == "hi"
    assert body["recognized_command"] == "start_awareness"

    session_resp = client.get("/api/session/default")
    assert session_resp.status_code == 200
    assert session_resp.json()["active_language"] == "hi"


def test_command_recognition_for_english_hindi_kannada():
    assert parse_voice_command("Start awareness") == ("start_awareness", None)
    assert parse_voice_command("Tell me what is around me") == ("start_awareness", None)
    assert parse_voice_command("Observe my surroundings") == ("start_awareness", None)
    assert parse_voice_command("Check again") == ("check_again", None)
    assert parse_voice_command("What has changed?") == ("check_again", None)
    assert parse_voice_command("What changed?") == ("check_again", None)
    assert parse_voice_command("Capture second view") == ("capture_second", None)
    assert parse_voice_command("How many people are there?") == ("follow_up", None)
    assert parse_voice_command("What objects can you see?") == ("follow_up", None)
    assert parse_voice_command("Did anything new appear?") == ("follow_up", None)
    assert parse_voice_command("Repeat that") == ("repeat", None)
    assert parse_voice_command("Speak slowly") == ("speak_slowly", None)
    assert parse_voice_command("High contrast") == ("high_contrast", None)
    assert parse_voice_command("What can you do?") == ("help", None)
    assert parse_voice_command("Stop listening") == ("stop_listening", None)
    assert parse_voice_command("Stop everything") == ("stop_everything", None)
    assert parse_voice_command("Switch to Hindi") == ("switch_language", "hi")
    assert parse_voice_command("Switch to Kannada") == ("switch_language", "kn")
    assert parse_voice_command("जागरूकता शुरू करें") == ("start_awareness", None)
    assert parse_voice_command("दूसरा दृश्य कैप्चर करें") == ("capture_second", None)
    assert parse_voice_command("ಅರಿವು ಪ್ರಾರಂಭಿಸಿ") == ("start_awareness", None)
    assert parse_voice_command("ಎರಡನೇ ನೋಟ ಸೆರೆಹಿಡಿಯಿರಿ") == ("capture_second", None)
    assert parse_voice_command("ಕನ್ನಡ ಭಾಷೆಯಲ್ಲಿ ಮಾತನಾಡಿ") == ("switch_language", "kn")


def test_registry_honest_capability_flags():
    assert len([k for k, v in LANGUAGE_REGISTRY.items() if v.eighth_schedule]) == 22
    assert LANGUAGE_REGISTRY["sat"].speech_recognition.supported is False
    assert LANGUAGE_REGISTRY["sat"].speech_recognition.tier == "unsupported"
    assert LANGUAGE_REGISTRY["ta"].speech_recognition.tier == "experimental"
    assert LANGUAGE_REGISTRY["kn"].demonstrable is True


def test_deduplicate_repetitive_hallucination_loops():
    from app.services.speech import deduplicate_repetitive_phrases

    # Punctuation / comma repeat loops
    loop1 = ", stop awareness, stop awareness, stop awareness, stop awareness, stop awareness"
    assert deduplicate_repetitive_phrases(loop1) == "stop awareness"

    # Multi-item repeating sequence
    loop2 = "table, table, person, phone, phone, phone, phone, phone"
    assert deduplicate_repetitive_phrases(loop2) == "table, person, phone"

    # Single token repeats
    loop3 = "phone phone phone phone phone"
    assert deduplicate_repetitive_phrases(loop3) == "phone"

    # Normal speech without repeats remains intact
    normal = "can you see a chair near the table"
    assert deduplicate_repetitive_phrases(normal) == "can you see a chair near the table"
