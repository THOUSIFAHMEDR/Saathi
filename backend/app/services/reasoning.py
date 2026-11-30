"""Hybrid contextual reasoning engine for SAATHI.

Fast path: structured reasoning directly over real YOLO detections, bounding-box relative positions,
comparison results, and conversational coreference context.
Optional advanced path: configurable local/remote LLM provider for complex open-ended interpretation
(disabled by default; never silently transmits images or audio).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import httpx

from app.config import settings
from app.languages import get_template_language, translate_object_name
from app.models.schemas import AskResponse, DetectedObject, IntentAnalysis, ObservationResult
from app.services.nlu import nlu_service
from app.services.response_builder import build_comparison_summary, format_class_counts
from app.services.session_store import ActiveSession


def describe_relative_position(det: DetectedObject, language: str) -> str:
    """Convert normalized bounding-box center & area into approximate image-relative phrasing."""
    lang = get_template_language(language)
    cx, _cy = det.center_normalized
    if cx < 0.36:
        horiz = {"en": "on the left", "hi": "बाईं ओर", "kn": "ಎಡಭಾಗದಲ್ಲಿ"}[lang]
    elif cx > 0.64:
        horiz = {"en": "on the right", "hi": "दाईं ओर", "kn": "ಬಲಭಾಗದಲ್ಲಿ"}[lang]
    else:
        horiz = {"en": "near the center", "hi": "बीच में", "kn": "ಮಧ್ಯಭಾಗದಲ್ಲಿ"}[lang]

    if det.area_ratio >= 0.22:
        dist = {"en": "close in the frame", "hi": "काफ़ी पास", "kn": "ಹತ್ತಿರದಲ್ಲಿ"}[lang]
    elif det.area_ratio <= 0.03:
        dist = {"en": "further back in the frame", "hi": "कुछ दूर", "kn": "ಸ್ವಲ್ಪ ದೂರದಲ್ಲಿ"}[lang]
    else:
        dist = ""

    return f"{horiz}, {dist}".strip(", ")


def build_environmental_context(session: ActiveSession) -> dict[str, Any]:
    """Construct compact structured environmental context for reasoning."""
    latest = session.observation_2 or session.observation_1
    objects_summary: list[dict[str, Any]] = []
    if latest:
        for det in latest.detections[:10]:
            objects_summary.append(
                {
                    "class": det.class_name,
                    "confidence": round(det.confidence, 2),
                    "position": describe_relative_position(det, "en"),
                }
            )
    return {
        "status": session.status,
        "language": session.active_language,
        "last_referenced_class": session.last_referenced_class,
        "latest_counts": latest.class_counts if latest else {},
        "latest_objects": objects_summary,
        "lighting_dim": latest.is_low_light if latest else None,
        "blurry": latest.is_blurry if latest else None,
        "previous_counts": session.observation_1.class_counts if (session.observation_1 and session.observation_2) else None,
        "changes": [
            {
                "class": ch.class_name,
                "type": ch.change_type,
                "before": ch.count_before,
                "after": ch.count_after,
            }
            for ch in (session.comparison.changes if session.comparison else [])
        ],
        "recent_turns": [
            {"role": t.role, "text": t.text, "class": t.referenced_class}
            for t in list(session.turns)[-4:]
        ],
    }


def _call_optional_advanced_provider(
    question: str,
    context: dict[str, Any],
    language: str,
) -> str | None:
    """Invoke an explicitly configured LLM endpoint using text-only structured context."""
    if not settings.adv_reasoning_enabled or not settings.adv_reasoning_url or not settings.adv_reasoning_model:
        return None
    url = settings.adv_reasoning_url.strip()
    is_local = url.startswith("http://127.0.0.1") or url.startswith("http://localhost")
    if not is_local and not settings.allow_remote_reasoning:
        return None
    if not is_local and not settings.adv_reasoning_api_key:
        logger.info("Optional remote reasoning provider skipped: Key not set.")
        return "Key not set: optional remote reasoning provider is enabled but no API key was provided."

    system_prompt = (
        "You are SAATHI, a concise voice accessibility companion for blind users. "
        f"Answer strictly in language code '{language}' using ONLY the provided structured JSON context. "
        "Never invent objects, colors, identities, distances in meters, or road/navigation safety claims."
    )
    payload = {
        "model": settings.adv_reasoning_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context: {json.dumps(context)}\nQuestion: {question}"},
        ],
        "temperature": 0.2,
        "max_tokens": 120,
    }
    headers = {"Content-Type": "application/json"}
    if settings.adv_reasoning_api_key:
        headers["Authorization"] = f"Bearer {settings.adv_reasoning_api_key}"

    try:
        with httpx.Client(timeout=settings.adv_reasoning_timeout_sec, trust_env=False) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if choices and choices[0].get("message", {}).get("content"):
                return str(choices[0]["message"]["content"]).strip()
            if isinstance(data.get("response"), str):
                return data["response"].strip()
    except Exception:
        return None
    return None


def _build_place_summary(obs: ObservationResult, lang: str) -> str:
    if not obs.class_counts:
        return {
            "en": "I don't see any recognized objects clearly right now, so I can't tell you much about this space. Try pointing the camera toward brighter light or nearby items.",
            "hi": "अभी मुझे कोई स्पष्ट वस्तु नहीं दिख रही है, इसलिए इस जगह के बारे में ज़्यादा नहीं बता सकता। कृपया बेहतर रोशनी में कैमरा घुमाएँ।",
            "kn": "ಈಗ ಯಾವುದೇ ವಸ್ತುಗಳು ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣಿಸುತ್ತಿಲ್ಲ, ಆದ್ದರಿಂದ ಈ ಸ್ಥಳದ ಬಗ್ಗೆ ಹೆಚ್ಚು ಹೇಳಲಾಗುತ್ತಿಲ್ಲ. ದಯವಿಟ್ಟು ಉತ್ತಮ ಬೆಳಕಿನಲ್ಲಿ ಕ್ಯಾಮೆರಾ ತೋರಿಸಿ.",
        }[lang]

    items_text = format_class_counts(obs.class_counts, lang)
    top_det = obs.detections[0] if obs.detections else None
    pos_phrase = ""
    if top_det:
        label = translate_object_name(top_det.class_name, 1, lang)
        pos = describe_relative_position(top_det, lang)
        pos_phrase = {
            "en": f" The clearest item is a {label} {pos}.",
            "hi": f" सबसे स्पष्ट {label} {pos} दिखाई दे रहा है।",
            "kn": f" ಅತ್ಯಂತ ಸ್ಪಷ್ಟವಾಗಿ {label} {pos} ಕಾಣುತ್ತಿದೆ.",
        }[lang]

    light_note = ""
    if obs.is_low_light:
        light_note = {
            "en": " The lighting is dim.",
            "hi": " यहाँ रोशनी कम है।",
            "kn": " ಇಲ್ಲಿ ಬೆಳಕು ಕಡಿಮೆಯಿದೆ.",
        }[lang]

    base = {
        "en": f"Around you, I can see {items_text}.{pos_phrase}{light_note}",
        "hi": f"आपके आसपास {items_text} दिखाई दे रहे हैं।{pos_phrase}{light_note}",
        "kn": f"ನಿಮ್ಮ ಸುತ್ತಮುತ್ತ {items_text} ಕಾಣುತ್ತಿವೆ.{pos_phrase}{light_note}",
    }[lang]
    return base


def reason_about_question(
    session: ActiveSession,
    question: str,
    language_override: str | None = None,
    analysis: IntentAnalysis | None = None,
) -> AskResponse:
    """Answer conversational and follow-up questions strictly grounded in session evidence."""
    t0 = time.perf_counter()
    lang = get_template_language(language_override or session.active_language)
    parsed = analysis or nlu_service.analyze(
        question,
        session_active=(session.status == "active"),
        has_observation=(session.observation_1 is not None or session.observation_2 is not None),
        last_referenced_class=session.last_referenced_class,
    )

    # 1. Handle clarification / repeat / "What do you mean?"
    if parsed.semantic_intent == "clarify" or parsed.command_intent == "clarify":
        if session.last_assistant_response:
            extra = session.last_response_details or ""
            ans = (
                f"{session.last_assistant_response} {extra}".strip()
                if extra
                else session.last_assistant_response
            )
            return AskResponse(
                session_id=session.session_id,
                question=question,
                answer=ans,
                language=lang,
                grounded=True,
                answered_from_data=True,
                referenced_observation="obs2" if session.observation_2 else ("obs1" if session.observation_1 else "none"),
                referenced_class=session.last_referenced_class,
                timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
            )

    # 2. No observations captured yet
    if session.observation_1 is None and session.observation_2 is None:
        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer={
                "en": "I haven't looked at your surroundings yet. Say Start awareness and I will check what is around you.",
                "hi": "मैंने अभी तक आपके आसपास नहीं देखा है। शुरू करने के लिए जागरूकता शुरू करो कहें।",
                "kn": "ನಾನು ಇನ್ನೂ ನಿಮ್ಮ ಸುತ್ತಮುತ್ತ ನೋಡಿಲ್ಲ. ಪ್ರಾರಂಭಿಸಲು ಅರಿವು ಪ್ರಾರಂಭಿಸಿ ಎಂದು ಹೇಳಿ.",
            }[lang],
            language=lang,
            grounded=True,
            answered_from_data=False,
            referenced_observation="none",
            needs_fresh_observation=(session.status == "active"),
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 3. Out-of-scope physical properties (color, road safety, identity, reading small text)
    if parsed.modifier == "out_of_scope" or parsed.semantic_intent == "out_of_scope":
        ctx = build_environmental_context(session)
        adv = _call_optional_advanced_provider(question, ctx, lang)
        if adv:
            return AskResponse(
                session_id=session.session_id,
                question=question,
                answer=adv,
                language=lang,
                grounded=True,
                answered_from_data=True,
                referenced_observation="obs2" if session.observation_2 else "obs1",
                reasoning_path="advanced_provider",
                timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
            )
        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer={
                "en": "I can only detect object types, counts, and rough left-or-right positions. I cannot verify colors, read text, identify people, or judge whether a road or seat is safe.",
                "hi": "मैं केवल वस्तुओं के प्रकार, उनकी गिनती और बाईं-दाईं स्थिति बता सकता हूँ। मैं रंग, लिखा हुआ पाठ, पहचान या सड़क सुरक्षा नहीं बता सकता।",
                "kn": "ನಾನು ವಸ್ತುಗಳ ಪ್ರಕಾರ, ಸಂಖ್ಯೆ ಮತ್ತು ಎಡ-ಬಲ ಸ್ಥಾನವನ್ನು ಮಾತ್ರ ಗುರುತಿಸಬಲ್ಲೆ. ಬಣ್ಣ, ಬರಹ, ವ್ಯಕ್ತಿಯ ಗುರುತು ಅಥವಾ ರಸ್ತೆ ಸುರಕ್ಷತೆಯನ್ನು ನಾನು ನಿರ್ಧರಿಸಲಾರೆ.",
            }[lang],
            language=lang,
            grounded=True,
            answered_from_data=False,
            referenced_observation="none",
            reasoning_path="limitation_notice",
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    latest_obs = session.observation_2 or session.observation_1
    latest_ref = "obs2" if session.observation_2 is not None else "obs1"
    assert latest_obs is not None

    now_utc = datetime.now(timezone.utc)
    cap_time = latest_obs.captured_at
    if cap_time.tzinfo is None:
        cap_time = cap_time.replace(tzinfo=timezone.utc)
    obs_age_seconds = max(0.0, (now_utc - cap_time).total_seconds())
    is_stale = obs_age_seconds > 20.0

    # 4. Previous observation ("What was there earlier?")
    if parsed.semantic_intent == "previous_observation" or parsed.modifier == "previous_observation":
        prev = session.observation_1
        assert prev is not None
        if not prev.class_counts:
            ans = {
                "en": "Earlier, I didn't detect any recognized objects clearly.",
                "hi": "पहले मुझे कोई पहचानी गई वस्तु स्पष्ट रूप से नहीं दिखी थी।",
                "kn": "ಮೊದಲು ಯಾವುದೇ ವಸ್ತುಗಳು ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣಿಸಿರಲಿಲ್ಲ.",
            }[lang]
            ans_en = "Earlier, I didn't detect any recognized objects clearly."
        else:
            summary = format_class_counts(prev.class_counts, lang)
            ans = {
                "en": f"Earlier, I detected {summary}.",
                "hi": f"पहले मुझे {summary} दिखाई दिए थे।",
                "kn": f"ಮೊದಲು {summary} ಕಂಡುಬಂದಿದ್ದವು.",
            }[lang]
            ans_en = f"Earlier, I detected {format_class_counts(prev.class_counts, 'en')}."
        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer=ans,
            answer_en=ans_en,
            language=lang,
            grounded=True,
            answered_from_data=True,
            referenced_observation="obs1",
            observation_age_seconds=round(obs_age_seconds, 1),
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 5. Place summary ("Tell me something useful about this place")
    if parsed.semantic_intent == "place_summary" or parsed.modifier == "place_summary":
        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer=_build_place_summary(latest_obs, lang),
            answer_en=_build_place_summary(latest_obs, "en"),
            language=lang,
            grounded=True,
            answered_from_data=True,
            referenced_observation=latest_ref,  # type: ignore[arg-type]
            observation_age_seconds=round(obs_age_seconds, 1),
            needs_fresh_observation=(session.status == "active" and is_stale),
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 5a. Spatial left / right queries ("What is on my left?", "What is on the right?")
    if parsed.modifier in ("spatial_left", "spatial_right"):
        is_left = parsed.modifier == "spatial_left"
        matching_spatial = [
            d for d in latest_obs.detections
            if (d.center_normalized[0] < 0.40 if is_left else d.center_normalized[0] > 0.60)
        ]
        counts = Counter(d.class_name for d in matching_spatial)
        side_en = "left" if is_left else "right"
        side_hi = "बाईं" if is_left else "दाईं"
        side_kn = "ಎಡಭಾಗದಲ್ಲಿ" if is_left else "ಬಲಭಾಗದಲ್ಲಿ"
        if counts:
            summary = format_class_counts(dict(counts), lang)
            summary_en = format_class_counts(dict(counts), "en")
            ans = {
                "en": f"On your {side_en}, I can see {summary}.",
                "hi": f"आपके {side_hi} ओर {summary} दिखाई दे रहे हैं।",
                "kn": f"ನಿಮ್ಮ {side_kn} {summary} ಕಾಣುತ್ತಿವೆ.",
            }[lang]
            ans_en = f"On your {side_en}, I can see {summary_en}."
        else:
            ans = {
                "en": f"I don't see any recognized objects on your {side_en} in the current frame.",
                "hi": f"वर्तमान दृश्य में आपके {side_hi} ओर कोई पहचानी गई वस्तु नहीं दिख रही है।",
                "kn": f"ಪ್ರಸ್ತುತ ನೋಟದಲ್ಲಿ ನಿಮ್ಮ {side_kn} ಯಾವುದೇ ವಸ್ತುಗಳು ಕಾಣಿಸುತ್ತಿಲ್ಲ.",
            }[lang]
            ans_en = f"I don't see any recognized objects on your {side_en} in the current frame."
        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer=ans,
            answer_en=ans_en,
            language=lang,
            grounded=True,
            answered_from_data=True,
            referenced_observation=latest_ref,  # type: ignore[arg-type]
            observation_age_seconds=round(obs_age_seconds, 1),
            needs_fresh_observation=(session.status == "active" and is_stale),
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 5b. "Anything else?" / "What else is there?"
    if parsed.modifier == "anything_else":
        excluded_class = session.last_referenced_class
        other_counts = {
            k: v for k, v in latest_obs.class_counts.items()
            if k != excluded_class
        }
        if other_counts:
            summary = format_class_counts(other_counts, lang)
            summary_en = format_class_counts(other_counts, "en")
            if excluded_class:
                excl_label = translate_object_name(excluded_class, 1, lang)
                ans = {
                    "en": f"Besides the {excl_label}, I can also see {summary}.",
                    "hi": f"{excl_label} के अलावा, मुझे {summary} भी दिखाई दे रहे हैं।",
                    "kn": f"{excl_label} ಹೊರತುಪಡಿಸಿ, {summary} ಕೂಡ ಕಾಣಿಸುತ್ತಿವೆ.",
                }[lang]
                ans_en = f"Besides the {excluded_class}, I can also see {summary_en}."
            else:
                ans = {
                    "en": f"I can also see {summary}.",
                    "hi": f"मुझे {summary} भी दिखाई दे रहे हैं।",
                    "kn": f"{summary} ಕೂಡ ಕಾಣಿಸುತ್ತಿವೆ.",
                }[lang]
                ans_en = f"I can also see {summary_en}."
        else:
            ans = {
                "en": "That is everything I can clearly detect right now.",
                "hi": "वर्तमान दृश्य में केवल यही वस्तुएँ स्पष्ट रूप से पहचानी गई हैं।",
                "kn": "ಸದ್ಯಕ್ಕೆ ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣಿಸುತ್ತಿರುವ ಎಲ್ಲಾ ವಸ್ತುಗಳು ಇಷ್ಟೇ.",
            }[lang]
            ans_en = "That is everything I can clearly detect right now."
        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer=ans,
            answer_en=ans_en,
            language=lang,
            grounded=True,
            answered_from_data=True,
            referenced_observation=latest_ref,  # type: ignore[arg-type]
            observation_age_seconds=round(obs_age_seconds, 1),
            needs_fresh_observation=(session.status == "active" and is_stale),
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 6. Object-specific queries & coreference ("Can you see a chair?", "Is it still there?", "Where is it?", "कितने people हैं?")
    if parsed.target_class is not None:
        cls_name = parsed.target_class
        count = latest_obs.class_counts.get(cls_name, 0)
        matching_dets = [d for d in latest_obs.detections if d.class_name == cls_name]
        label = translate_object_name(cls_name, max(count, 1), lang)

        # Comparative change for this specific object if user asked "more/fewer" or "disappeared"
        if parsed.modifier in ("more_or_fewer", "disappeared") and session.comparison is not None:
            ch = next((c for c in session.comparison.changes if c.class_name == cls_name), None)
            if ch:
                if ch.change_type == "increased":
                    ans = {
                        "en": f"Yes, {label} increased from {ch.count_before} to {ch.count_after}.",
                        "hi": f"हाँ, {label} {ch.count_before} से बढ़कर {ch.count_after} हो गए हैं।",
                        "kn": f"ಹೌದು, {label} ಸಂಖ್ಯೆ {ch.count_before} ರಿಂದ {ch.count_after} ಕ್ಕೆ ಹೆಚ್ಚಾಗಿದೆ.",
                    }[lang]
                elif ch.change_type == "decreased":
                    ans = {
                        "en": f"{label} decreased from {ch.count_before} to {ch.count_after}.",
                        "hi": f"{label} {ch.count_before} से घटकर {ch.count_after} हो गए हैं।",
                        "kn": f"{label} ಸಂಖ್ಯೆ {ch.count_before} ರಿಂದ {ch.count_after} ಕ್ಕೆ ಕಡಿಮೆಯಾಗಿದೆ.",
                    }[lang]
                elif ch.change_type == "disappeared":
                    ans = {
                        "en": f"The {label} seen earlier is no longer detected.",
                        "hi": f"पहले दिखा {label} अब दिखाई नहीं दे रहा है।",
                        "kn": f"ಮೊದಲು ಕಂಡಿದ್ದ {label} ಈಗ ಕಾಣಿಸುತ್ತಿಲ್ಲ.",
                    }[lang]
                else:
                    ans = {
                        "en": f"Yes, {ch.count_after} {label} now visible.",
                        "hi": f"हाँ, अब {ch.count_after} {label} दिख रहे हैं।",
                        "kn": f"ಹೌದು, ಈಗ {ch.count_after} {label} ಕಾಣುತ್ತಿವೆ.",
                    }[lang]
                return AskResponse(
                    session_id=session.session_id,
                    question=question,
                    answer=ans,
                    language=lang,
                    grounded=True,
                    answered_from_data=True,
                    referenced_observation="comparison",
                    referenced_class=cls_name,
                    timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
                )

        if count == 0:
            if parsed.modifier == "still_there":
                ans = {
                    "en": f"No, a {label} is not detected in the current view.",
                    "hi": f"नहीं, वर्तमान दृश्य में कोई {label} नहीं दिख रहा है।",
                    "kn": f"ಇಲ್ಲ, ಪ್ರಸ್ತುತ ನೋಟದಲ್ಲಿ ಯಾವುದೇ {label} ಕಾಣಿಸುತ್ತಿಲ್ಲ.",
                }[lang]
            else:
                ans = {
                    "en": f"No {label} is detected in the current view.",
                    "hi": f"वर्तमान दृश्य में कोई {label} नहीं मिला।",
                    "kn": f"ಪ್ರಸ್ತುತ ನೋಟದಲ್ಲಿ ಯಾವುದೇ {label} ಕಂಡುಬಂದಿಲ್ಲ.",
                }[lang]
        else:
            pos_text = describe_relative_position(matching_dets[0], lang) if matching_dets else ""
            conf_pct = round(matching_dets[0].confidence * 100) if matching_dets else 0
            # Never claim same physical identity across frames when answering "still there"
            if parsed.modifier == "still_there":
                ans = {
                    "en": f"Yes, {count} {label} is currently visible {pos_text}.",
                    "hi": f"हाँ, अभी {count} {label} {pos_text} दिख रहा है।",
                    "kn": f"ಹೌದು, ಈಗ {count} {label} {pos_text} ಕಾಣಿಸುತ್ತಿದೆ.",
                }[lang]
            elif parsed.modifier == "position":
                ans = {
                    "en": f"I detect {count} {label} {pos_text}.",
                    "hi": f"{count} {label} {pos_text} दिखाई दे रहा है।",
                    "kn": f"{count} {label} {pos_text} ಕಾಣುತ್ತಿದೆ.",
                }[lang]
            else:
                ans = {
                    "en": f"Yes, {count} {label} detected {pos_text}.",
                    "hi": f"हाँ, {count} {label} {pos_text} पहचाने गए।",
                    "kn": f"ಹೌದು, {count} {label} {pos_text} ಪತ್ತೆಯಾಗಿವೆ.",
                }[lang]
            session.last_response_details = f"Confidence {conf_pct}%."

        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer=ans,
            language=lang,
            grounded=True,
            answered_from_data=True,
            referenced_observation=latest_ref,  # type: ignore[arg-type]
            referenced_class=cls_name,
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 7. Comparison / Disappeared / Change questions ("What changed?", "Has anything disappeared?")
    if (
        parsed.semantic_intent in ("check_changes", "check_again")
        or "change" in question.lower()
        or parsed.modifier in ("check_changes", "disappeared", "more_or_fewer")
    ):
        if session.comparison is None:
            return AskResponse(
                session_id=session.session_id,
                question=question,
                answer={
                    "en": "I only have one observation so far. Say Check again and I will capture a fresh view to compare.",
                    "hi": "मेरे पास अभी केवल एक ही अवलोकन है। तुलना के लिए फिर से देखो कहें।",
                    "kn": "ನನ್ನ ಬಳಿ ಈಗ ಕೇವಲ ಒಂದು ವೀಕ್ಷಣೆ ಮಾತ್ರ ಇದೆ. ಹೋಲಿಕೆಗಾಗಿ ಮತ್ತೆ ನೋಡಿ ಎಂದು ಹೇಳಿ.",
                }[lang],
                language=lang,
                grounded=True,
                answered_from_data=False,
                referenced_observation=latest_ref,  # type: ignore[arg-type]
                needs_fresh_observation=(session.status == "active"),
                timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
            )
        if parsed.modifier == "disappeared":
            gone = [c for c in session.comparison.changes if c.change_type == "disappeared"]
            if not gone:
                ans = {
                    "en": "Nothing from the previous observation has disappeared.",
                    "hi": "पिछले अवलोकन से कोई भी वस्तु गायब नहीं हुई है।",
                    "kn": "ಹಿಂದಿನ ವೀಕ್ಷಣೆಯಿಂದ ಯಾವುದೇ ವಸ್ತು ಕಾಣೆಯಾಗಿಲ್ಲ.",
                }[lang]
            else:
                counts = {c.class_name: c.count_before for c in gone}
                ans = {
                    "en": f"No longer detected: {format_class_counts(counts, lang)}.",
                    "hi": f"अब नहीं दिख रहे: {format_class_counts(counts, lang)}।",
                    "kn": f"ಈಗ ಕಾಣಿಸುತ್ತಿಲ್ಲ: {format_class_counts(counts, lang)}.",
                }[lang]
            return AskResponse(
                session_id=session.session_id,
                question=question,
                answer=ans,
                language=lang,
                grounded=True,
                answered_from_data=True,
                referenced_observation="comparison",
                timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
            )

        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer=build_comparison_summary(session.comparison, lang),
            language=lang,
            grounded=True,
            answered_from_data=True,
            referenced_observation="comparison",
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 8. General surroundings / visible objects ("What is around me?", "What objects can you see?")
    if parsed.semantic_intent in ("describe_surroundings", "object_query") or "new" in question.lower():
        if "new" in question.lower() or "नया" in question or "ಹೊಸ" in question:
            if session.comparison is not None:
                appeared = [c for c in session.comparison.changes if c.change_type == "appeared"]
                if not appeared:
                    ans = {
                        "en": "No newly appearing objects were detected.",
                        "hi": "कोई नई वस्तु नहीं दिखी।",
                        "kn": "ಯಾವುದೇ ಹೊಸ ವಸ್ತುಗಳು ಕಂಡುಬಂದಿಲ್ಲ.",
                    }[lang]
                else:
                    counts = {c.class_name: c.count_after for c in appeared}
                    ans = {
                        "en": f"Newly detected: {format_class_counts(counts, lang)}.",
                        "hi": f"नए दिखाई दिए: {format_class_counts(counts, lang)}।",
                        "kn": f"ಹೊಸದಾಗಿ ಕಂಡುಬಂದಿವೆ: {format_class_counts(counts, lang)}.",
                    }[lang]
                return AskResponse(
                    session_id=session.session_id,
                    question=question,
                    answer=ans,
                    language=lang,
                    grounded=True,
                    answered_from_data=True,
                    referenced_observation="comparison",
                    timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
                )
        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer=_build_place_summary(latest_obs, lang),
            answer_en=_build_place_summary(latest_obs, "en"),
            language=lang,
            grounded=True,
            answered_from_data=True,
            referenced_observation=latest_ref,  # type: ignore[arg-type]
            observation_age_seconds=round(obs_age_seconds, 1),
            needs_fresh_observation=(session.status == "active" and is_stale),
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 9. Optional advanced provider fallback for complex conversational queries
    ctx = build_environmental_context(session)
    adv = _call_optional_advanced_provider(question, ctx, lang)
    if adv:
        return AskResponse(
            session_id=session.session_id,
            question=question,
            answer=adv,
            language=lang,
            grounded=True,
            answered_from_data=True,
            referenced_observation=latest_ref,  # type: ignore[arg-type]
            reasoning_path="advanced_provider",
            timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
        )

    # 10. Grounded natural limitation notice (never robotic command list)
    visible = (
        format_class_counts(latest_obs.class_counts, lang)
        if latest_obs.class_counts
        else None
    )
    if visible:
        limitation = {
            "en": f"I'm not sure how to answer that from object detection alone. Right now I can see {visible}.",
            "hi": f"मैं वस्तु पहचान के आधार पर इसका सटीक उत्तर नहीं दे सकता। अभी मुझे {visible} दिख रहे हैं।",
            "kn": f"ವಸ್ತು ಗುರುತಿಸುವಿಕೆಯ ಆಧಾರದ ಮೇಲೆ ಇದಕ್ಕೆ ನಾನು ಸ್ಪಷ್ಟ ಉತ್ತರ ನೀಡಲಾರೆ. ಸದ್ಯಕ್ಕೆ {visible} ಕಾಣುತ್ತಿವೆ.",
        }[lang]
    else:
        limitation = {
            "en": "I'm not sure how to answer that yet, and I don't see any recognized objects clearly in the current frame.",
            "hi": "मैं अभी इसका उत्तर नहीं दे सकता, और वर्तमान दृश्य में कोई स्पष्ट वस्तु भी नहीं दिख रही है।",
            "kn": "ಇದಕ್ಕೆ ನಾನು ಇನ್ನೂ ಉತ್ತರಿಸಲಾರೆ, ಮತ್ತು ಪ್ರಸ್ತುತ ನೋಟದಲ್ಲಿ ಯಾವುದೇ ವಸ್ತುಗಳು ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣಿಸುತ್ತಿಲ್ಲ.",
        }[lang]

    return AskResponse(
        session_id=session.session_id,
        question=question,
        answer=limitation,
        language=lang,
        grounded=True,
        answered_from_data=False,
        referenced_observation=latest_ref,  # type: ignore[arg-type]
        reasoning_path="limitation_notice",
        timing_ms={"reasoning_ms": round((time.perf_counter() - t0) * 1000, 2)},
    )
