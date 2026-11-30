"""Multilingual speech recognition service using Faster-Whisper (base, CPU INT8 default).

Optimized for low-latency in-memory audio decoding, per-utterance language detection,
and mixed-language transcription without locking to the first conversation turn.
"""

from __future__ import annotations

import io
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path
from threading import Lock

import av
import numpy as np

from app.config import settings

# Keep Hugging Face / CTranslate2 caches inside the project workspace.
os.environ.setdefault("HF_HOME", str(settings.model_cache_dir / "hf"))

from faster_whisper import WhisperModel

from app.languages import (
    DEMONSTRABLE_LANGUAGES,
    LANGUAGE_REGISTRY,
    classify_utterance_language,
    detect_script_language,
    normalize_language_code,
    resolve_utterance_language,
)
from app.models.schemas import TranscriptionResult
from app.services.nlu import nlu_service
from app.services.vision import detect_compute_device

logger = logging.getLogger("saathi.speech")
ALLOWED_AUDIO_EXTENSIONS = {".webm", ".ogg", ".wav", ".mp3", ".m4a", ".mp4", ".flac"}
WHISPER_SAMPLE_RATE = 16000
_KNOWN_SILENCE_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thank you very much",
    "thank you very much.",
    "thanks for watching",
    "thanks for watching.",
    "you",
    "you.",
    "bye",
    "bye.",
    "...",
    "subtitles by",
    "subtitles by the amara.org community",
}
_SAATHI_STT_HOTWORDS = (
    "Start awareness, capture second view, check again, what changed, "
    "what is around me, stop listening, stop everything, chair, table, "
    "laptop, person, phone, bottle, headphones"
)


def deduplicate_repetitive_phrases(text: str) -> str:
    """Detect and collapse repetitive token/phrase loops (e.g. 'phone, phone, phone...').

    Prevents Whisper decoder loop artifacts from polluting NLU and speech output.
    """
    if not text:
        return ""

    # 1. Comma / punctuation-separated repetition collapse
    parts = [p.strip() for p in re.split(r"[,;।\n]+", text) if p.strip()]
    if len(parts) >= 3:
        counts = Counter(p.lower() for p in parts)
        most_common_phrase, most_common_count = counts.most_common(1)[0]
        if most_common_count >= 3 and (most_common_count / len(parts)) > 0.4:
            seen: set[str] = set()
            deduped: list[str] = []
            for p in parts:
                p_clean = p.lower()
                if p_clean not in seen:
                    seen.add(p_clean)
                    deduped.append(p)
            text = ", ".join(deduped)

    # 2. Word-level consecutive repetition collapse
    words = text.split()
    if len(words) >= 4:
        collapsed_words: list[str] = []
        for w in words:
            clean_w = re.sub(r"[^\w]", "", w.lower())
            prev_clean = (
                re.sub(r"[^\w]", "", collapsed_words[-1].lower())
                if collapsed_words
                else ""
            )
            if clean_w and clean_w == prev_clean:
                continue
            collapsed_words.append(w)

        # 3. Two-word phrase loop collapse (e.g. 'stop awareness stop awareness stop awareness')
        if len(collapsed_words) >= 4:
            clean_collapsed: list[str] = []
            i = 0
            while i < len(collapsed_words):
                if (
                    i + 3 < len(collapsed_words)
                    and collapsed_words[i].lower() == collapsed_words[i + 2].lower()
                    and collapsed_words[i + 1].lower() == collapsed_words[i + 3].lower()
                ):
                    clean_collapsed.append(collapsed_words[i])
                    clean_collapsed.append(collapsed_words[i + 1])
                    i += 4
                    while (
                        i + 1 < len(collapsed_words)
                        and collapsed_words[i].lower() == clean_collapsed[-2].lower()
                        and collapsed_words[i + 1].lower() == clean_collapsed[-1].lower()
                    ):
                        i += 2
                else:
                    clean_collapsed.append(collapsed_words[i])
                    i += 1
            collapsed_words = clean_collapsed

        text = " ".join(collapsed_words)

    return text.strip(" ,.")


class SpeechAudioError(ValueError):
    """Raised when uploaded audio is empty, invalid, unsupported, or silent."""


def decode_audio_to_mono_16k(source: str | bytes) -> tuple[np.ndarray, float]:
    """Decode audio file path or in-memory bytes to 16 kHz mono float32 PCM via PyAV."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=WHISPER_SAMPLE_RATE)
    chunks: list[np.ndarray] = []

    open_target = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with av.open(open_target) as container:
        if not container.streams.audio:
            raise SpeechAudioError("Uploaded file contains no audio stream.")
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rframe in resampled_frames:
                if rframe is None:
                    continue
                arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
                if arr.size > 0:
                    chunks.append(arr)

        for rframe in resampler.resample(None):
            if rframe is None:
                continue
            arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
            if arr.size > 0:
                chunks.append(arr)

    if not chunks:
        raise SpeechAudioError("Recorded audio contains no decodable audio frames.")

    audio = np.concatenate(chunks)
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    duration = round(float(audio.size) / float(WHISPER_SAMPLE_RATE), 2)
    return audio, duration


class SpeechService:
    """Loads Faster-Whisper multilingual model once and reuses it across requests."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._infer_lock = Lock()
        self._model: WhisperModel | None = None
        self._load_error: str | None = None
        self._device, self._cuda_available, _ = detect_compute_device(settings.device)
        self._compute_type = (
            "float16" if self._device == "cuda" else settings.whisper_compute_type
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def device(self) -> str:
        return self._device

    def load_model(self) -> WhisperModel:
        """Load Faster-Whisper multilingual model once and cache it locally."""
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
                try:
                    model = WhisperModel(
                        settings.whisper_model,
                        device=self._device,
                        compute_type=self._compute_type,
                        cpu_threads=settings.whisper_cpu_threads,
                        download_root=str(settings.model_cache_dir),
                        local_files_only=True,
                    )
                except Exception:
                    model = WhisperModel(
                        settings.whisper_model,
                        device=self._device,
                        compute_type=self._compute_type,
                        cpu_threads=settings.whisper_cpu_threads,
                        download_root=str(settings.model_cache_dir),
                        local_files_only=False,
                    )
                self._model = model
                self._load_error = None
                return self._model
            except Exception as exc:
                self._load_error = str(exc)
                raise

    @staticmethod
    def _validate_extension(filename: str | None, content_type: str | None) -> str:
        ext = Path(filename).suffix.lower() if filename else ""
        if ext in ALLOWED_AUDIO_EXTENSIONS:
            return ext
        ct = (content_type or "").lower()
        mapping = {
            "audio/webm": ".webm",
            "video/webm": ".webm",
            "audio/ogg": ".ogg",
            "audio/wav": ".wav",
            "audio/x-wav": ".wav",
            "audio/wave": ".wav",
            "audio/mpeg": ".mp3",
            "audio/mp4": ".m4a",
            "audio/x-m4a": ".m4a",
            "audio/flac": ".flac",
        }
        for key, mapped_ext in mapping.items():
            if key in ct:
                return mapped_ext
        raise SpeechAudioError(
            f"Unsupported audio format ({filename or content_type or 'unknown'}). Supported: webm, ogg, wav, mp3, m4a, flac."
        )

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        session_id: str,
        current_active_language: str = "en",
        preferred_language: str | None = None,
        session_active: bool = False,
        has_observation: bool = False,
        last_referenced_class: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe uploaded audio bytes in memory with per-utterance language detection."""
        t_start = time.perf_counter()
        if not audio_bytes:
            raise SpeechAudioError("Recorded audio is empty. Please hold and speak clearly.")
        if len(audio_bytes) > settings.max_audio_bytes:
            raise SpeechAudioError("Recorded audio exceeds maximum size limit (15 MB).")

        suffix = self._validate_extension(filename, content_type)

        t_dec0 = time.perf_counter()
        try:
            audio_16k, duration = decode_audio_to_mono_16k(audio_bytes)
        except SpeechAudioError:
            raise
        except Exception as exc:
            raise SpeechAudioError(f"Could not decode audio file: {exc}") from exc
        decode_ms = round((time.perf_counter() - t_dec0) * 1000, 2)

        if audio_16k.size < int(0.15 * WHISPER_SAMPLE_RATE):
            raise SpeechAudioError("Recording was too short. Please speak for at least half a second.")

        # Remove microphone DC bias before measuring levels and normalizing
        audio_16k = audio_16k - float(np.mean(audio_16k))
        peak = float(np.max(np.abs(audio_16k)))
        rms = float(np.sqrt(np.mean(np.square(audio_16k))))

        if peak < 1e-4 or rms < 5e-5:
            raise SpeechAudioError(
                "Microphone recorded digital silence. Check that your microphone is not muted."
            )

        normalized_audio = audio_16k
        if 0.001 <= peak < 0.45:
            gain = min(15.0, 0.55 / peak)
            normalized_audio = np.clip(audio_16k * gain, -1.0, 1.0)

        # Pre-segmented short utterances (<= 6.5s) come from frontend VAD; avoid running Silero VAD
        # a second time on short clips (which clips consonant starts and doubles STT latency).
        use_vad = duration > 6.5
        infer_audio = (
            normalized_audio
            if use_vad
            else np.pad(normalized_audio, (1600, 1600), mode="constant")
        )
        is_short = duration <= 4.5
        # For short clips, greedy decode (beam=1, temp=0.0) is 2-3x faster and eliminates
        # hallucination cascades on background noise / silence
        beam_width = 1 if is_short else max(1, settings.whisper_beam_size)
        temps = [0.0] if is_short else [0.0, 0.2]
        # Strict token caps prevent runaway Whisper decoder hallucination loops (e.g. 15s loops on 3s clips)
        max_tokens = max(25, min(75, int(duration * 12)))
        max_allowed_chars = max(60, min(180, int(duration * 25)))

        t_stt0 = time.perf_counter()
        model = self.load_model()
        with self._infer_lock:
            segments_iter, info = model.transcribe(
                infer_audio,
                language=None,  # Independent per-utterance multilingual detection
                task="transcribe",
                vad_filter=use_vad,
                vad_parameters=(
                    {
                        "threshold": 0.30,
                        "min_speech_duration_ms": 120,
                        "min_silence_duration_ms": 400,
                        "speech_pad_ms": 200,
                    }
                    if use_vad
                    else None
                ),
                beam_size=beam_width,
                temperature=temps,
                repetition_penalty=1.25,
                no_repeat_ngram_size=3,
                max_new_tokens=max_tokens,
                no_speech_threshold=0.65,
                log_prob_threshold=-1.2,
                condition_on_previous_text=False,
                hallucination_silence_threshold=0.5,
                hotwords=_SAATHI_STT_HOTWORDS,
            )
            raw_segments = []
            total_chars = 0
            for seg in segments_iter:
                t = seg.text.strip()
                if not t or float(getattr(seg, "no_speech_prob", 0.0)) >= 0.78 or "www." in t.lower():
                    continue
                raw_segments.append(seg)
                total_chars += len(t)
                if total_chars >= max_allowed_chars:
                    logger.info("Early stopping STT iterator at %d chars (duration=%.1fs)", total_chars, duration)
                    break

            candidate = " ".join(seg.text.strip() for seg in raw_segments).strip()
            candidate = deduplicate_repetitive_phrases(candidate)
            transcript = "" if candidate.lower() in _KNOWN_SILENCE_HALLUCINATIONS else candidate
            used_fallback = False

            if not transcript and use_vad and rms >= 0.004:
                used_fallback = True
                fb_iter, info = model.transcribe(
                    normalized_audio,
                    language=None,
                    task="transcribe",
                    vad_filter=False,
                    beam_size=beam_width,
                    temperature=temps,
                    repetition_penalty=1.25,
                    no_repeat_ngram_size=3,
                    max_new_tokens=max_tokens,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.72,
                    log_prob_threshold=-1.2,
                    hotwords=_SAATHI_STT_HOTWORDS,
                )
                fb_segments = []
                fb_chars = 0
                for seg in fb_iter:
                    t = seg.text.strip()
                    if not t or float(getattr(seg, "no_speech_prob", 0.0)) >= 0.78 or "www." in t.lower():
                        continue
                    fb_segments.append(seg)
                    fb_chars += len(t)
                    if fb_chars >= max_allowed_chars:
                        break
                fb_candidate = deduplicate_repetitive_phrases(" ".join(seg.text.strip() for seg in fb_segments).strip())
                if fb_candidate.lower() not in _KNOWN_SILENCE_HALLUCINATIONS:
                    transcript = fb_candidate

            whisper_initial_lang = getattr(info, "language", "en") or "en"
            whisper_initial_prob = round(float(getattr(info, "language_probability", 0.0) or 0.0), 4)
            raw_lang = whisper_initial_lang
            lang_prob = whisper_initial_prob
            t_first_pass = round((time.perf_counter() - t_stt0) * 1000, 2)

            # Evaluate initial transcript using multi-signal classifier before deciding whether a retry is warranted
            initial_cls = classify_utterance_language(
                transcript=transcript,
                whisper_lang=raw_lang,
                whisper_prob=lang_prob,
                current_session_lang=current_active_language,
                preferred_lang=preferred_language,
            )

            all_probs = dict(getattr(info, "all_language_probs", []) or [])
            kn_prob = all_probs.get("kn", 0.0)
            hi_prob = all_probs.get("hi", 0.0)

            # Targeted multi-pass for Indian languages (Kannada & Hindi):
            # Crucial Rule: NEVER run a retry pass if the first pass already produced recognized English words
            # or native Indic script! A retry pass adds 2-3s of latency and can hallucinate false Hindi classification.
            retry_attempted = False
            test_indian_lang: str | None = None
            retry_transcript: str | None = None
            retry_accepted = False
            t_retry_ms = 0.0

            is_clear_english = (initial_cls.detected_language == "en" and initial_cls.reason == "transcript_lexical_english")
            has_native_script = bool(detect_script_language(transcript))

            if not is_clear_english and not has_native_script:
                if current_active_language in ("kn", "hi") and (raw_lang == "en" and lang_prob < 0.50):
                    test_indian_lang = current_active_language
                elif preferred_language in ("kn", "hi") and (raw_lang == "en" and lang_prob < 0.50):
                    test_indian_lang = preferred_language
                elif kn_prob >= 0.35 and kn_prob >= hi_prob and raw_lang != "kn":
                    test_indian_lang = "kn"
                elif hi_prob >= 0.35 and raw_lang != "hi":
                    test_indian_lang = "hi"

            if test_indian_lang and test_indian_lang != raw_lang:
                retry_attempted = True
                t_ret0 = time.perf_counter()
                logger.info(
                    "Targeted %s STT retry pass (raw=%s, prob=%.2f, kn_prob=%.2f, hi_prob=%.2f)",
                    test_indian_lang,
                    raw_lang,
                    lang_prob,
                    kn_prob,
                    hi_prob,
                )
                alt_iter, _ = model.transcribe(
                    infer_audio,
                    language=test_indian_lang,
                    task="transcribe",
                    vad_filter=False,
                    beam_size=1,
                    temperature=0.0,
                    repetition_penalty=1.25,
                    no_repeat_ngram_size=3,
                    max_new_tokens=max_tokens,
                    condition_on_previous_text=False,
                    hallucination_silence_threshold=0.5,
                    hotwords=_SAATHI_STT_HOTWORDS,
                )
                alt_segments = []
                alt_chars = 0
                for seg in alt_iter:
                    t = seg.text.strip()
                    if not t or float(getattr(seg, "no_speech_prob", 0.0)) >= 0.78 or "www." in t.lower():
                        continue
                    alt_segments.append(seg)
                    alt_chars += len(t)
                    if alt_chars >= max_allowed_chars:
                        break
                alt_cand = deduplicate_repetitive_phrases(" ".join(seg.text.strip() for seg in alt_segments).strip())
                retry_transcript = alt_cand
                t_retry_ms = round((time.perf_counter() - t_ret0) * 1000, 2)

                script = detect_script_language(alt_cand)
                alt_cls = classify_utterance_language(alt_cand, test_indian_lang, 0.80, current_active_language, preferred_language)

                # Only accept alternate pass if it produced native script or genuine romanized Indic vocabulary
                if alt_cand and (script == test_indian_lang or (alt_cls.detected_language == test_indian_lang and not alt_cls.is_fallback)):
                    logger.info("Targeted %s pass succeeded (script=%s): %s", test_indian_lang, script, alt_cand)
                    transcript = alt_cand
                    raw_lang = test_indian_lang
                    lang_prob = max(lang_prob, 0.75)
                    retry_accepted = True
                else:
                    logger.info("Targeted %s pass rejected; retaining original transcript: %s", test_indian_lang, transcript)

        stt_ms = round((time.perf_counter() - t_stt0) * 1000, 2)

        logger.info(
            "Transcribed ext=%s dur=%.2fs peak=%.4f rms=%.4f fallback=%s decode=%.1fms stt=%.1fms",
            suffix,
            duration,
            peak,
            rms,
            used_fallback,
            decode_ms,
            stt_ms,
        )

        clean_tokens = [w for w in re.findall(r"\w+", transcript) if len(w) > 0]
        if not transcript or not clean_tokens:
            raise SpeechAudioError(
                "No clear speech detected in the recording. Please try speaking closer to the microphone."
            )

        final_cls = classify_utterance_language(
            transcript=transcript,
            whisper_lang=raw_lang,
            whisper_prob=lang_prob,
            current_session_lang=current_active_language,
            preferred_lang=preferred_language,
        )

        detected_lang = final_cls.detected_language
        lang_prob = final_cls.confidence
        entry = LANGUAGE_REGISTRY.get(detected_lang)
        detected_name = entry.name if entry else detected_lang

        t_nlu0 = time.perf_counter()
        analysis = nlu_service.analyze(
            transcript,
            session_active=session_active,
            has_observation=has_observation,
            last_referenced_class=last_referenced_class,
        )
        nlu_ms = round((time.perf_counter() - t_nlu0) * 1000, 2)

        if analysis.command_intent == "switch_language" and analysis.target_language:
            next_active_lang = analysis.target_language
            notice = None
        else:
            next_active_lang = final_cls.response_language
            fallback_entry = LANGUAGE_REGISTRY.get(normalize_language_code(next_active_lang))
            fallback_name = fallback_entry.name if fallback_entry else next_active_lang
            if detected_lang not in DEMONSTRABLE_LANGUAGES and final_cls.is_fallback:
                notice = f"Detected {detected_name}; keeping responses in {fallback_name}."
            elif detected_lang not in DEMONSTRABLE_LANGUAGES:
                notice = (
                    f"Detected {detected_name}, which does not have verified SAATHI response templates yet. "
                    f"Responding in {fallback_name}."
                )
            else:
                notice = None

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return TranscriptionResult(
            session_id=session_id,
            text=transcript,
            detected_language=detected_lang,
            detected_language_name=detected_name,
            language_confidence=lang_prob,
            duration_seconds=duration,
            recognized_command=analysis.command_intent,
            semantic_analysis=analysis,
            target_language=analysis.target_language,
            active_language=next_active_lang,
            language_supported_for_speech_templates=(detected_lang in DEMONSTRABLE_LANGUAGES),
            notice=notice,
            timing_ms={
                "decode_ms": decode_ms,
                "first_pass_ms": t_first_pass,
                "retry_ms": t_retry_ms,
                "stt_ms": stt_ms,
                "nlu_ms": nlu_ms,
                "total_ms": total_ms,
            },
            whisper_language=whisper_initial_lang,
            whisper_confidence=whisper_initial_prob,
            transcript_language=final_cls.transcript_language,
            retry_attempted=retry_attempted,
            retry_target_language=test_indian_lang,
            retry_transcript=retry_transcript,
            retry_accepted=retry_accepted,
            language_selection_reason=final_cls.reason,
            session_language_before=current_active_language,
            session_language_after=next_active_lang,
            response_language=next_active_lang,
            build_id=settings.build_id,
        )


speech_service = SpeechService()
